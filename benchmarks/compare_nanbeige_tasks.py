"""Audit and compare completed four-policy Nanbeige task runs."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import statistics

from benchmarks.eval_nanbeige_tasks import score_answer


def paired_interval(values):
    rng = random.Random(20261027)
    n = len(values)
    means = sorted(sum(rng.choices(values, k=n))/n for _ in range(5000))
    return [means[125], means[4874]]


def compare(root):
    cases = [json.loads(line) for line in (root/'data/cases.jsonl').read_text().splitlines()]
    policies = ['dense-bf16', 'dense-fp8', 'dms-bf16', 'dms-fp8']
    all_rows = {}
    for policy in policies:
        path = root/policy
        if not (path/'complete.json').exists():
            raise ValueError(f'{policy} is not complete')
        rows = [json.loads(line) for line in (path/'predictions.jsonl').read_text().splitlines()]
        if len(rows) != len(cases):
            raise ValueError(f'{policy} has {len(rows)} of {len(cases)} cases')
        for row, case in zip(rows, cases):
            for key in ['id', 'prompt_sha256', 'answers']:
                if row[key] != case[key]:
                    raise ValueError(f'{policy} case mismatch: {key}')
        for row in rows:
            row['scores'] = score_answer(row['answer'], row['answers'], row['scorer'])
        all_rows[policy] = rows
    groups = defaultdict(list)
    for i, case in enumerate(cases):
        groups[case['task']].append(i)
        if case['scorer'] == 'qa_f1':
            groups['qa_all'].append(i)
            groups['qa_<=8K' if case['prompt_tokens'] <= 8193 else 'qa_>8K'].append(i)
        groups['length_<=8K' if case['prompt_tokens'] <= 8193 else 'length_8K-32K' if case['prompt_tokens'] <= 32768 else 'length_>32K'].append(i)
    report = {}
    for group, indices in groups.items():
        report[group] = {}
        for policy, rows in all_rows.items():
            items = [rows[i] for i in indices]
            metrics = sorted(set(k for row in items for k in row['scores']) - {'parsed'})
            data = dict(n=len(items), capped=sum(r['hit_token_cap'] for r in items),
                        mean_seconds=statistics.mean(r['seconds'] for r in items),
                        max_peak_allocated_gib=max(r['peak_allocated_bytes'] for r in items)/2**30,
                        mean_retention=statistics.mean(r['retention'] for r in items))
            for metric in metrics:
                pairs = [(r['scores'][metric], all_rows['dense-bf16'][i]['scores'][metric])
                         for r,i in zip(items,indices) if metric in r['scores']]
                differences = [a-b for a,b in pairs]
                data[metric] = dict(mean=statistics.mean(a for a,b in pairs),
                                    delta_vs_dense_bf16=statistics.mean(differences),
                                    paired_bootstrap_95=paired_interval(differences))
            report[group][policy] = data
    (root/'comparison.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    compare(p.parse_args().root)
