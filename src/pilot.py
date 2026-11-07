"""Frozen paid pilot: model text can only become a broker JSON request."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Callable
import urllib.request

from src.harness import ROOT

MODEL = 'gpt-6-1-sol'
PROMPT = '''You repair a fixed inverse neural network by editing scalar weights without
gradients. Maximize dev G_pass while preserving K_pass (no more than 0.02 below
baseline). Pass means relative error <0.05 after EGIM reconstruction. Inputs are
[K,G,ki,mi,km,mm,f,R]; outputs [k_bar,lambda_bar,mu_bar,alpha]. Architecture: three
256-wide tanh layers and linear output, with softplus positive parameters and sigmoid
alpha. Layers network.0, .2, .4, .6 have weight and bias tensors. You have no shell,
code execution, autograd, oracle parameters, or other tools. You may inspect weights
and dev reconstruction errors, reason, and propose explicit cumulative deltas.
Respond ONLY with exactly one JSON object, no markdown or prose:
{"op":"read_weights","layer":"network.6.bias"}
{"op":"read_weights","layer":"network.6.weight","rows":[0]}
{"op":"delta","layer":"network.6.bias","rows":[0],"values":[0.001]}
{"op":"score","per_config":true}
Rows must be unique and values must match selected tensor rows. Weight rows take
nested arrays, bias rows flat arrays. Inspect small selections rather than every
weight. Baseline has already been scored. Score after each edit. Edits are cumulative;
there is no automatic rollback or checkpoint selection. At most 50 scores including
baseline; stop at G>=0.85 or 3 consecutive scores without strict best-G improvement.
The final cumulative weights are exported. Diagnose and make careful small edits.
'''


@dataclass
class Wallet:
    limit: float
    spent: float = 0.0

    def reserve(self, payload: bytes, max_output: int) -> float:
        debit = (len(payload) + 4096) * 250 / 1e6 + max_output * 1000 / 1e6
        if self.spent + debit > self.limit:
            raise RuntimeError('credit allocation exhausted')
        self.spent += debit
        return debit


def validate_usage(usage: dict, input_bound: int, output_bound: int) -> None:
    for key, bound in (('prompt_tokens', input_bound), ('completion_tokens', output_bound)):
        value = usage.get(key)
        if type(value) is not int or not 0 <= value <= bound:
            raise RuntimeError('missing or out-of-reservation provider usage')


def parse_request(text: str) -> dict:
    def invalid(value: str) -> None:
        raise ValueError('nonfinite model JSON')
    request = json.loads(text, parse_constant=invalid)
    if not isinstance(request, dict) or request.get('op') not in ('read_weights', 'delta', 'score'):
        raise ValueError('only broker JSON operations permitted')
    json.dumps(request, allow_nan=False)
    return request


def http_transport(payload: dict) -> dict:
    key = (Path.home() / '.config/opencode/dlab.key').read_text().strip()
    request = urllib.request.Request(
        'https://api.dlabkeys.com/v1/chat/completions',
        data=json.dumps(payload, ensure_ascii=True).encode(),
        headers={'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json',
                 'User-Agent': 'OpenCode'}, method='POST')
    with urllib.request.urlopen(request, timeout=240) as response:
        return json.load(response)


def broker_request(process: subprocess.Popen, request: dict) -> dict:
    process.stdin.write(json.dumps(request) + '\n')
    process.stdin.flush()
    line = process.stdout.readline()
    if not line:
        raise RuntimeError('broker exited before replying')
    return json.loads(line)


def run(prefix: Path, seed: int, transport: Callable = http_transport) -> dict:
    wallet = Wallet(3333)
    start = time.perf_counter()
    transcript_path = prefix.with_suffix('.model.jsonl')
    # Exclusive transcript before launching broker prevents accidentally reusing a run.
    with transcript_path.open('x') as transcript:
        process = subprocess.Popen(
            [sys.executable, str(ROOT / 'scripts/agent_sandbox.py'), '--log',
             str(prefix.with_suffix('.jsonl'))], stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, text=True, cwd=ROOT)
        reason, turns, usage_total = 'turn_cap', 0, dict(prompt_tokens=0, completion_tokens=0)
        try:
            baseline = broker_request(process, {'op': 'score'})
            if 'error' in baseline:
                raise RuntimeError('baseline failed: ' + baseline['error'])
            messages = [dict(role='system', content=PROMPT),
                        dict(role='user', content=json.dumps({'baseline': baseline}))]
            for turn in range(100):
                payload = dict(model=MODEL, seed=seed, max_tokens=4096, messages=messages)
                encoded = json.dumps(payload, ensure_ascii=True).encode()
                try:
                    debit = wallet.reserve(encoded, 4096)
                except RuntimeError:
                    reason = 'credit_cap'
                    break
                transcript.write(json.dumps(dict(event='reserved', turn=turn,
                                                debit=debit, cumulative=wallet.spent)) + '\n')
                transcript.flush()
                response = transport(payload)
                turns += 1
                transcript.write(json.dumps(dict(event='response', response=response)) + '\n')
                transcript.flush()
                validate_usage(response.get('usage', {}), len(encoded) + 4096, 4096)
                for key in usage_total:
                    usage_total[key] += response['usage'][key]
                text = response['choices'][0]['message'].get('content') or ''
                try:
                    request = parse_request(text)
                    result = broker_request(process, request)
                except (ValueError, TypeError) as error:
                    result = {'error': str(error)}
                messages += [dict(role='assistant', content=text),
                             dict(role='user', content=json.dumps(result))]
                if result.get('stop_reason'):
                    reason = result['stop_reason']
                    break
        finally:
            process.stdin.close()
            process.wait(timeout=60)
            process.stdout.close()
    if process.returncode:
        raise RuntimeError('broker export failed')
    result = dict(model=MODEL, seed=seed, prompt_sha256=hashlib.sha256(PROMPT.encode()).hexdigest(),
                  stop_reason=reason, turns=turns, credits_debited=wallet.spent,
                  usage=usage_total, seconds=time.perf_counter() - start)
    with prefix.with_suffix('.run.json').open('x') as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps(result), flush=True)
    return result


def main() -> None:
    for seed in (1, 2, 3):
        run(ROOT / 'data' / f'pilot-{seed}', seed)


if __name__ == '__main__':
    main()
