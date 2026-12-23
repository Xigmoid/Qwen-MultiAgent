import json

from applications.visual_coding_synthesis import annotate_tasks, convert_to_openai


def _task_record(status='passed'):
    return {
        'id': 'demo-000001-abc1234567',
        'source': 'demo',
        'index': 1,
        'query': 'draw a chart',
        'status': status,
        'model': 'demo-model',
        'rounds': 2,
        'approved': True,
        'approved_round': 2,
        'duration_seconds': 12.3,
        'started_at': '2026-12-23T12:00:00+08:00',
        'artifacts_dir': 'workspace/demo/demo-000001-abc1234567/run',
        'messages': [
            {'role': 'system', 'content': 'system prompt'},
            {'role': 'user', 'content': [{'image': '/Users/alice/ref.png'}, {'text': 'reproduce'}]},
            {'role': 'assistant', 'content': '```python\nprint(1)\n```', 'reasoning_content': 'think'},
            {'role': 'user', 'content': 'fix labels'},
            {'role': 'assistant', 'content': '```python\nprint(2)\n```'},
            {'role': 'user', 'content': 'APPROVED\nlooks good'},
        ],
    }


def test_load_tasks_supports_strings_and_objects(tmp_path):
    tasks_dir = tmp_path / 'tasks'
    tasks_dir.mkdir()
    (tasks_dir / 'demo.json').write_text(json.dumps([
        'first task',
        {'id': 'custom', 'query': 'second task', 'image': 'ref.png', 'rounds': 3},
    ]), encoding='utf-8')

    tasks = annotate_tasks._load_tasks(tasks_dir, 'demo')

    assert len(tasks) == 2
    assert tasks[0]['id'].startswith('demo-000001-')
    assert tasks[0]['query'] == 'first task'
    assert 'image' not in tasks[0]
    assert tasks[1]['id'] == 'custom'
    assert tasks[1]['image'] == str((tasks_dir / 'ref.png').resolve())
    assert tasks[1]['rounds'] == 3


def test_completed_ids_only_counts_passed(tmp_path):
    path = tmp_path / 'demo.jsonl'
    path.write_text('\n'.join(json.dumps({'id': qid, 'status': status}) for qid, status in [
        ('a', 'passed'), ('b', 'timeout'), ('c', 'error'), ('d', 'passed'),
    ]) + '\n', encoding='utf-8')
    assert annotate_tasks._completed_ids(path) == {'a', 'd'}


def test_run_task_collects_record_and_artifacts(tmp_path, monkeypatch):
    class FakeHarness:

        def __init__(self, **kwargs):
            self.work_dir = annotate_tasks.Path(kwargs['work_dir'])
            self.kwargs = kwargs

        def run(self, messages):
            run_dir = self.work_dir / '20260101_000000_abc123'
            run_dir.mkdir(parents=True, exist_ok=True)
            record = [
                {'role': 'system', 'content': 'sys'},
                {'role': 'user', 'content': 'draw sine'},
                {'role': 'assistant', 'content': '```python\nprint(1)\n```'},
                {'role': 'user', 'content': 'fix labels'},
                {'role': 'assistant', 'content': '```python\nprint(2)\n```'},
            ]
            (run_dir / 'record.json').write_text(json.dumps(record), encoding='utf-8')
            (run_dir / 'verifier_log.json').write_text(json.dumps([
                {'round': 1, 'approved': False, 'observation': {'success': True}},
                {'round': 2, 'approved': True, 'observation': {'success': True}},
            ]), encoding='utf-8')
            (run_dir / 'visual_coding_round_1.py').write_text('print(1)', encoding='utf-8')
            (run_dir / 'visual_coding_round_2.py').write_text('print(2)', encoding='utf-8')
            (run_dir / 'sine.png').write_bytes(b'png')
            yield []

    monkeypatch.setattr(annotate_tasks, 'build_visual_coding_agent', lambda **kwargs: FakeHarness(**kwargs))
    task = {
        'id': 'demo-000001-abc',
        'source': 'demo',
        'index': 1,
        'query': 'draw sine',
    }
    record = annotate_tasks._run_task(task, None, 0, 3, 60, tmp_path)

    assert record['status'] == 'passed'
    assert record['rounds'] == 2
    assert record['approved'] is True
    assert record['approved_round'] == 2
    assert record['final_answer'] == '```python\nprint(2)\n```'
    assert record['tool_summary'] == {
        'code_rounds': 2,
        'exec_successes': 2,
        'exec_failures': 0,
        'generated_files': ['sine.png'],
    }
    assert record['artifacts_dir'] == 'workspace/demo/demo-000001-abc/20260101_000000_abc123'
    assert record['messages'][0]['role'] == 'system'
    assert len(record['verifier_log']) == 2


def test_convert_record_trims_trailing_feedback_and_sanitizes():
    sample, reason = convert_to_openai._convert_record(_task_record(), 'demo', 'keep')

    assert reason == ''
    assert sample['messages'][-1]['role'] == 'assistant'
    assert len(sample['messages']) == 5
    assert sample['messages'][1]['content'] == '[Image: ref.png]\nreproduce'
    assert sample['messages'][2]['reasoning_content'] == 'think'
    assert sample['metadata']['approved'] is True
    assert sample['metadata']['message_count'] == 5
    assert convert_to_openai._validate_sample(sample) == []


def test_convert_record_reasoning_policies():
    stripped, _ = convert_to_openai._convert_record(_task_record(), 'demo', 'strip')
    inlined, _ = convert_to_openai._convert_record(_task_record(), 'demo', 'inline')

    assert 'reasoning_content' not in stripped['messages'][2]
    assert 'reasoning_content' not in inlined['messages'][2]
    assert inlined['messages'][2]['content'].startswith('[THINK]\nthink')


def test_convert_record_redacts_paths_and_api_keys():
    record = _task_record()
    record['messages'][4]['content'] = ('see /Users/alice/project/secret.py and '
                                        'sk-1234567890abcdefghijklmnop')
    sample, _ = convert_to_openai._convert_record(record, 'demo', 'keep')

    content = sample['messages'][4]['content']
    assert '<ABS_PATH>' in content
    assert '<API_KEY>' in content
    assert '/Users/alice' not in content


def test_convert_record_skips_non_passed():
    sample, reason = convert_to_openai._convert_record(_task_record(status='timeout'), 'demo', 'keep')
    assert sample is None
    assert reason == 'status=timeout'


def test_convert_cli_writes_openai_file(tmp_path):
    input_dir = tmp_path / 'inputs'
    input_dir.mkdir()
    records = [_task_record(), _task_record(status='error')]
    records[1]['id'] = 'demo-000002-def'
    (input_dir / 'demo.jsonl').write_text('\n'.join(json.dumps(r) for r in records) + '\n', encoding='utf-8')
    output = tmp_path / 'visual_coding.json'

    convert_to_openai.main(['--input-dir', str(input_dir), '--output', str(output), '--pretty'])

    result = json.loads(output.read_text(encoding='utf-8'))
    assert result['counts'] == {'records': 2, 'samples': 1, 'unique_ids': 1, 'skipped': 1, 'invalid': 0}
    assert len(result['samples']) == 1
    assert result['samples'][0]['metadata']['annotation_source'] == 'demo'
    assert convert_to_openai._validate_sample(result['samples'][0]) == []


def test_convert_record_include_failed_flag():
    sample, reason = convert_to_openai._convert_record(
        _task_record(status='timeout'), 'demo', 'keep', include_failed=True)
    assert reason == ''
    assert sample is not None
    assert sample['messages'][-1]['role'] == 'assistant'
