"""Prepare and run a paired, judge-free Nanbeige task evaluation."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import string
import time
import zipfile


def digest(value):
    return hashlib.sha256(value).hexdigest()


def normalize(text):
    text = ''.join(c for c in text.lower() if c not in string.punctuation)
    return ' '.join(re.sub(r'\b(a|an|the)\b', ' ', text).split())


def score_answer(prediction, answers, scorer):
    if scorer == 'choice':
        match = re.match(r'^\s*\(?([A-D])\)?(?:[.)]?\s*\n|[.)]\s+)', prediction)
        if not match:
            match = re.fullmatch(r'\s*\(?([A-D])\)?[.\s]*', prediction)
        if not match:
            match = re.search(r'(?:answer is|answer:)\s*\(?([A-D])\)?', prediction, re.I)
        value = match.group(1).upper() if match else None
        return {'accuracy': float(value in answers), 'parsed': value}
    pred = normalize(prediction).split()
    f1 = 0.0
    for answer in answers:
        ref = normalize(answer).split()
        common = sum((Counter(pred) & Counter(ref)).values())
        if common:
            f1 = max(f1, 2 * common / (len(pred) + len(ref)))
    return {'f1': f1, 'exact_match': float(any(normalize(prediction) == normalize(a) for a in answers))}


def prompt_for(task, row):
    if task == 'longbench_v2':
        options = '\n'.join(f'{letter}. {row["choice_" + letter]}' for letter in 'ABCD')
        return (f'Read the document and answer the multiple-choice question. Return only the letter A, B, C, or D.\n\n'
                f'Document:\n{row["context"]}\n\nQuestion: {row["question"]}\n{options}\nAnswer:')
    instruction = 'Answer the question using the document. Return only a concise answer, without explanation.'
    if task == 'qasper':
        instruction += ' If it cannot be answered, return "unanswerable". For yes/no questions return "yes", "no", or "unanswerable".'
    return f'{instruction}\n\nDocument:\n{row["context"]}\n\nQuestion: {row["input"]}\nAnswer:'


def prepare(args):
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=True)
    destination = root / 'cases.jsonl'
    if destination.exists():
        raise FileExistsError(destination)
    archive = hf_hub_download('THUDM/LongBench', 'data.zip', repo_type='dataset', revision='5e628be450b7e67fb7ae6e201bd6d8f7056f7672')
    selected = []
    sources = [{'repo': 'THUDM/LongBench', 'file': archive, 'sha256': digest(Path(archive).read_bytes())}]
    def convert(task, row):
        text = tokenizer.apply_chat_template([{'role': 'user', 'content': prompt_for(task, row)}], tokenize=False,
                                              add_generation_prompt=True, enable_thinking=False)
        ids = tokenizer.encode(text, add_special_tokens=False)
        return dict(id=task + ':' + row['_id'], task=task, prompt_ids=ids, prompt_tokens=len(ids),
                    prompt_sha256=digest(json.dumps(ids).encode()), answers=[row['answer']] if task == 'longbench_v2' else row['answers'],
                    scorer='choice' if task == 'longbench_v2' else 'qa_f1', source_length=row['length'])
    rng = random.Random(20261027)
    with zipfile.ZipFile(archive) as z:
        for task in ['hotpotqa', '2wikimqa', 'musique', 'qasper', 'multifieldqa_en', 'narrativeqa']:
            rows = [json.loads(line) for line in z.read(f'data/{task}.jsonl').decode().splitlines()]
            rng.shuffle(rows)
            buckets = defaultdict(list)
            for row in rows:
                case = convert(task, row)
                n = case['prompt_tokens']
                if n <= 98304:
                    buckets['short' if n <= 8193 else 'medium' if n <= 32768 else 'long'].append(case)
            counts = {'short': 4, 'medium': 12, 'long': 4}
            chosen = []
            for bucket, count in counts.items():
                chosen.extend(buckets[bucket][:count])
            remaining = [c for group in buckets.values() for c in group if c['id'] not in {x['id'] for x in chosen}]
            chosen.extend(remaining[:20-len(chosen)])
            selected.extend(chosen)
            print(task, {k: len(v) for k,v in buckets.items()}, 'selected', len(chosen), flush=True)
    if args.include_v2:
        path = hf_hub_download('THUDM/LongBench-v2', 'data.json', repo_type='dataset')
        sources.append({'repo': 'THUDM/LongBench-v2', 'file': path, 'sha256': digest(Path(path).read_bytes())})
        rows = json.loads(Path(path).read_text())
        rng.shuffle(rows)
        # Select without looking at answers or model outputs. No context truncation.
        for row in rows:
            case = convert('longbench_v2', row)
            if 32768 < case['prompt_tokens'] <= 98304:
                case.update(domain=row['domain'], difficulty=row['difficulty'])
                selected.append(case)
                if sum(c['task'] == 'longbench_v2' for c in selected) == 24:
                    break
    with destination.open('w') as f:
        for case in selected:
            f.write(json.dumps(case, ensure_ascii=False) + '\n')
    manifest = dict(model=args.model, seed=20261027, sources=sources, cases=len(selected),
                    cases_sha256=digest(destination.read_bytes()), thinking=False, truncation=False,
                    protocol='Custom length-stratified LongBench subset; not an official leaderboard score',
                    counts=dict(Counter(c['task'] for c in selected)),
                    length_bins=dict(Counter('<=8K' if c['prompt_tokens'] <= 8193 else '8K-32K' if c['prompt_tokens'] <= 32768 else '>32K' for c in selected)))
    (root / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(manifest, indent=2), flush=True)


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row['task']].append(row)
    return {task: dict(n=len(items), **{metric: sum(x['scores'][metric] for x in items) / len(items)
                                      for metric in items[0]['scores'] if metric != 'parsed'},
                       capped=sum(x['hit_token_cap'] for x in items),
                       mean_seconds=sum(x['seconds'] for x in items) / len(items)) for task, items in groups.items()}


def run(args):
    import torch
    from fastdms import LLM, SamplingParams
    os.environ['FASTDMS_COMPACT_GREEDY_FAST_LOOP'] = '0'
    os.environ['FASTDMS_COMPACT_DECODE_CUDAGRAPH'] = '0'
    cases_path = Path(args.cases)
    cases = [json.loads(line) for line in cases_path.read_text().splitlines()]
    if args.limit:
        cases = cases[:args.limit]
    maximum = max(c['prompt_tokens'] for c in cases) + args.max_tokens
    kwargs = dict(enforce_eager=True, max_model_len=maximum, max_num_batched_tokens=maximum,
                  max_num_seqs=1, gpu_memory_utilization=0.94, kv_cache_dtype=args.kv_dtype,
                  num_page_override=math.ceil(maximum / 256))
    if args.metadata:
        kwargs.update(compact_kv_enabled=True, compact_kv_retention_mode='dms',
                      compact_kv_capacity_tokens=8 * maximum, dms_metadata_path=args.metadata)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    predictions = out / 'predictions.jsonl'
    rows = []
    if predictions.exists():
        if not args.resume:
            raise FileExistsError(predictions)
        rows = [json.loads(line) for line in predictions.read_text().splitlines()]
        for row, case in zip(rows, cases):
            if row['id'] != case['id'] or row['prompt_sha256'] != case['prompt_sha256']:
                raise ValueError('Resume prompt identity mismatch')
        previous = json.loads((out / 'run.json').read_text())
        if (previous['cases_sha256'] != digest(cases_path.read_bytes())
                or previous['kv_dtype'] != args.kv_dtype or previous['metadata'] != args.metadata
                or previous['max_tokens'] != args.max_tokens):
            raise ValueError('Resume configuration mismatch')
    start = time.perf_counter()
    llm = LLM(args.model, **kwargs)
    provenance = dict(model=args.model, metadata=args.metadata, kv_dtype=args.kv_dtype, gpu=torch.cuda.get_device_name(),
                      physical_gpu=os.environ.get('CUDA_VISIBLE_DEVICES'), torch=torch.__version__, config=kwargs,
                      max_tokens=args.max_tokens, temperature=0, cases_sha256=digest(cases_path.read_bytes()),
                      load_seconds=time.perf_counter()-start)
    if args.metadata:
        provenance['metadata_sha256'] = digest(Path(args.metadata).read_bytes())
    run_path = out / ('resume-run.json' if args.resume else 'run.json')
    run_path.write_text(json.dumps(provenance, indent=2) + '\n')
    # Warm up kernels independently of benchmark answers.
    llm.generate([[1, 2, 3]], SamplingParams(temperature=0, max_tokens=2), use_tqdm=False)
    for index, case in enumerate(cases):
        if index < len(rows):
            continue
        llm.scheduler.block_manager.clear_prefix_cache()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        llm.add_request(case['prompt_ids'], SamplingParams(temperature=0, max_tokens=args.max_tokens))
        output, _ = llm.step()
        torch.cuda.synchronize()
        prefill = time.perf_counter()-start
        manager = llm.model_runner.compact_kv_manager
        live_cells = sum(int(s.live_counts.sum().item()) for s in manager.seq_states.values()) if manager else 52*8*case['prompt_tokens']
        outputs = list(output)
        while not llm.is_finished():
            output, _ = llm.step()
            outputs.extend(output)
        torch.cuda.synchronize()
        elapsed = time.perf_counter()-start
        if len(outputs) != 1:
            raise RuntimeError(f'Expected one completed output, received {len(outputs)}')
        ids = outputs[0][1]
        text = llm.tokenizer.decode(ids, skip_special_tokens=True)
        answer = text.rsplit('</think>', 1)[-1].strip()
        row = {k: v for k,v in case.items() if k != 'prompt_ids'}
        row.update(prediction=text, answer=answer, output_ids=ids, output_tokens=len(ids),
                   scores=score_answer(answer, case['answers'], case['scorer']), hit_token_cap=len(ids) >= args.max_tokens,
                   seconds=elapsed, prefill_seconds=prefill, decode_seconds=elapsed-prefill,
                   peak_allocated_bytes=torch.cuda.max_memory_allocated(), peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                   prefill_live_head_tokens=live_cells, retention=live_cells/(52*8*case['prompt_tokens']))
        with predictions.open('a') as f:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
        rows.append(row)
        (out / 'summary.json').write_text(json.dumps(summarize(rows), indent=2) + '\n')
        print(json.dumps(dict(index=index+1, total=len(cases), id=case['id'], tokens=case['prompt_tokens'],
                              scores=row['scores'], answer=answer, seconds=elapsed, retention=row['retention'])), flush=True)
    (out / 'complete.json').write_text(json.dumps({'cases': len(rows), 'summary': summarize(rows)}, indent=2)+'\n')
    # LLMEngine registers its own process-exit cleanup.


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['prepare', 'run'])
    p.add_argument('--model', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--include-v2', action='store_true')
    p.add_argument('--cases')
    p.add_argument('--metadata')
    p.add_argument('--kv-dtype', choices=['bfloat16', 'float8_e4m3fn'], default='bfloat16')
    p.add_argument('--max-tokens', type=int, default=256)
    p.add_argument('--limit', type=int)
    p.add_argument('--resume', action='store_true')
    args = p.parse_args()
    if args.action == 'prepare':
        prepare(args)
    else:
        run(args)


if __name__ == '__main__':
    main()
