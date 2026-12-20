import pytest
from benchmarks.eval_nanbeige_tasks import normalize, score_answer, prompt_for, summarize


def test_qa_metrics():
    assert normalize('The Cat, a dog!') == 'cat dog'
    assert score_answer('The blue whale.', ['blue whale'], 'qa_f1') == {'f1': 1.0, 'exact_match': 1.0}
    assert score_answer('blue', ['blue whale'], 'qa_f1')['f1'] == pytest.approx(2/3)
    assert score_answer('none', ['blue whale'], 'qa_f1')['f1'] == 0
    assert score_answer('', ['yes'], 'qa_f1')['f1'] == 0
    assert score_answer('yes', ['no', 'yes'], 'qa_f1')['f1'] == 1


def test_choice_metrics():
    for text in ['A', '(A)', 'A.', 'The correct answer is (A).', 'A\n\nExplanation: text', 'A. Explanation: text']:
        assert score_answer(text, ['A'], 'choice')['accuracy'] == 1
    assert score_answer('B', ['A'], 'choice')['accuracy'] == 0
    assert score_answer('A or B', ['A'], 'choice')['accuracy'] == 0
    assert score_answer('', ['A'], 'choice')['parsed'] is None


def test_prompt_has_context_question_and_no_reference():
    row = dict(context='document', input='question', answers=['secret'])
    prompt = prompt_for('qasper', row)
    assert 'document' in prompt and 'question' in prompt
    assert 'secret' not in prompt
    assert 'unanswerable' in prompt


def test_comparison_rejects_incomplete_runs(tmp_path):
    from benchmarks.compare_nanbeige_tasks import compare, paired_interval
    (tmp_path / 'data').mkdir()
    (tmp_path / 'data/cases.jsonl').write_text('')
    with pytest.raises(ValueError, match='not complete'):
        compare(tmp_path)
    assert paired_interval([0, 0, 0]) == [0, 0]


def test_summary_keeps_tasks_separate():
    rows = [dict(task='qa', scores={'f1': 0.5, 'exact_match': 0}, hit_token_cap=False, seconds=2),
            dict(task='mc', scores={'accuracy': 1, 'parsed': 'A'}, hit_token_cap=True, seconds=3)]
    result = summarize(rows)
    assert result['qa']['f1'] == 0.5
    assert result['mc']['accuracy'] == 1
    assert result['mc']['capped'] == 1
    assert 'parsed' not in result['mc']
