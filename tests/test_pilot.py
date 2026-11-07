"""Paid requests must remain bounded; model output is data, never executable."""
import importlib.util
import json

import pytest


def module():
    assert importlib.util.find_spec('src.pilot'), 'pilot controller missing'
    from src import pilot
    return pilot


def test_credit_reservation_and_fail_closed_usage():
    p = module()
    wallet = p.Wallet(10)
    debit = wallet.reserve(b'x' * 1000, 4096)
    assert debit == pytest.approx(5.37)
    with pytest.raises(RuntimeError, match='credit'):
        wallet.reserve(b'x' * 1000, 4096)
    assert wallet.spent == pytest.approx(5.37)
    with pytest.raises(RuntimeError, match='usage'):
        p.validate_usage({}, 100, 20)
    with pytest.raises(RuntimeError, match='usage'):
        p.validate_usage({'prompt_tokens': 101, 'completion_tokens': 2}, 100, 20)
    p.validate_usage({'prompt_tokens': 99, 'completion_tokens': 20}, 100, 20)


def test_only_broker_operations_allowed():
    p = module()
    assert p.parse_request('{"op":"score"}') == {'op': 'score'}
    for value in ('{"op":"shell","command":"pwd"}', '[]',
                  '{"op":"delta","values":[NaN]}', '{"op":"_isolation_probe"}'):
        with pytest.raises(ValueError):
            p.parse_request(value)


def test_real_broker_fake_model_stops_and_exports(tmp_path):
    p = module()
    # Broker requires repo-local paths; tmp directory override is not exposed to model.
    from src.harness import ROOT
    import uuid
    prefix = ROOT / 'data' / ('test-pilot-' + uuid.uuid4().hex)
    requests = []

    def fake(payload):
        requests.append(payload)
        return {'choices': [{'message': {'content': '{"op":"score"}'}}],
                'usage': {'prompt_tokens': 100, 'completion_tokens': 10}}

    try:
        result = p.run(prefix, seed=1, transport=fake)
        assert result['stop_reason'] == 'stagnation'
        assert result['turns'] == 3
        assert prefix.with_suffix('.pt').exists()
        events = [json.loads(line) for line in prefix.with_suffix('.jsonl').read_text().splitlines()]
        assert [e['evaluations'] for e in events if e['event'] == 'score'] == [1, 2, 3, 4]
        assert all('test.json' not in json.dumps(r) and 'ood.json' not in json.dumps(r)
                   for r in requests)
        assert result['credits_debited'] > 0
    finally:
        for suffix in ('.pt', '.jsonl', '.model.jsonl', '.run.json'):
            prefix.with_suffix(suffix).unlink(missing_ok=True)
