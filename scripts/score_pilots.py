"""Trusted post-run evaluation; never feeds results back into the repair model."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.harness import ROOT, load_net, score


def main() -> None:
    torch.set_num_threads(1)
    splits = {name: json.loads((ROOT / 'data/splits' / f'{name}.json').read_text())
              for name in ('dev', 'test', 'ood')}
    original = load_net()
    baseline = score(original, splits['test']['configs'], True)
    old_g = np.array(baseline['per_config']['G_error']) < 0.05
    reachable = (~old_g) & (np.array(splits['test']['oracle_errors'])[:, 1] < 0.05)
    assert reachable.sum() == 175
    results = {}
    for arm, path in [('B0', None), ('B1', ROOT / 'data/b1.pt'),
                      ('B2', ROOT / 'data/b2.pt')] + [
                          (f'pilot-{i}', ROOT / f'data/pilot-{i}.pt') for i in (1, 2, 3)]:
        net = load_net(path)
        metrics = {name: score(net, split['configs']) for name, split in splits.items()}
        detailed = score(net, splits['test']['configs'], True)
        new_g = np.array(detailed['per_config']['G_error']) < 0.05
        total = sum(v.numel() for v in original.state_dict().values())
        changed = sum(int((v != original.state_dict()[k]).sum())
                      for k, v in net.state_dict().items())
        result = dict(scores=metrics, fixed_on_175=int((reachable & new_g).sum()),
                      broken_original_G_passes=int((old_g & ~new_g).sum()),
                      changed_scalars=changed, fraction_weights_changed=changed / total,
                      K_change_points=100 * (metrics['test']['K_pass'] - baseline['K_pass']))
        if arm.startswith('pilot'):
            result['run'] = json.loads((ROOT / 'data' / f'{arm}.run.json').read_text())
        results[arm] = result
    with (ROOT / 'data/pilot-results.json').open('x') as stream:
        json.dump(results, stream, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
