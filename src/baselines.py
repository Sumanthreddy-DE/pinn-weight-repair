"""CPU gradient comparators; only the frozen harness reports pass rates."""
import argparse
import json
import time
from pathlib import Path

import torch

from src.harness import ROOT, SUBJECT, load_net, load_subject, sample_configs, score
from src.sandbox import Budget

SEED = 20261106
INPUT_KEYS = ('K2', 'G2', 'ki', 'mi', 'km', 'mm', 'f', 'R')


def inputs(configs: list[dict]) -> torch.Tensor:
    return torch.tensor([[c[k] for k in INPUT_KEYS] for c in configs], dtype=torch.float32)


def physics_loss(net: torch.nn.Module, rows: torch.Tensor) -> torch.Tensor:
    params = net(rows).double()
    x = rows.double()
    K, G = load_subject()[2].compute_effective_properties_torch(
        x[:, 2], x[:, 3], x[:, 4], x[:, 5],
        *params.unbind(dim=1), x[:, 6], x[:, 7])
    loss = (1.5 * ((K - x[:, 0]) / x[:, 0]) ** 2
            + ((G - x[:, 1]) / x[:, 1]) ** 2).mean() / 2.5
    if not torch.isfinite(loss):
        raise RuntimeError('nonfinite reconstruction loss')
    return loss


def update(net: torch.nn.Module, rows: torch.Tensor,
           optimizer: torch.optim.Optimizer) -> float:
    net.train()
    optimizer.zero_grad()
    loss = physics_loss(net, rows)
    loss.backward()
    if any(p.grad is None or not torch.isfinite(p.grad).all() for p in net.parameters()):
        raise RuntimeError('nonfinite or missing gradient')
    optimizer.step()
    return float(loss.detach())


def fine_tune(net: torch.nn.Module, configs: list[dict], lr: float = 0.001) -> dict:
    rows = inputs(configs)
    optimizer = torch.optim.Adam(net.parameters(), lr=lr)
    budget, history = Budget(), []
    metrics = score(net, configs)
    budget.record(metrics['G_pass'])
    history.append(dict(step=0, score=metrics))
    while budget.reason is None:
        loss = update(net, rows, optimizer)
        metrics = score(net, configs)
        budget.record(metrics['G_pass'])
        history.append(dict(step=len(history), loss=loss, score=metrics))
    return dict(steps=len(history) - 1, stop_reason=budget.reason, history=history)


def retraining_data(n_added: int = 5000) -> tuple[torch.Tensor, list[dict]]:
    cache = json.loads((SUBJECT / 'checkpoints/dataset_cache.json').read_text())
    keys = ('K_eff', 'G_eff', 'kappa_inc', 'mu_inc', 'kappa_mat', 'mu_mat', 'f', 'R')
    cached = torch.tensor(list(zip(*(cache[k] for k in keys))), dtype=torch.float32)
    added = sample_configs(n_added, SEED)
    return torch.cat((cached, inputs(added))), added


def fresh_net() -> torch.nn.Module:
    normalization = load_net().norm_params
    torch.manual_seed(SEED)
    return load_subject()[3].PINN(hidden_dims=(256, 256, 256), norm_params=normalization)


def train_epochs(net: torch.nn.Module, rows: torch.Tensor,
                 optimizer: torch.optim.Optimizer, epochs: int,
                 batch_size: int = 256) -> list[float]:
    losses = []
    for _ in range(epochs):
        order = torch.randperm(len(rows))
        total = 0.0
        for batch in order.split(batch_size):
            total += update(net, rows[batch], optimizer) * len(batch)
        losses.append(total / len(rows))
    return losses


def project_runtime(seconds: float, measured_epochs: int, total_epochs: int) -> float:
    return seconds * total_epochs / measured_epochs


def check_runtime(seconds: float, approved: bool) -> None:
    if seconds > 3600 and not approved:
        raise RuntimeError('projected runtime exceeds one hour; user approval required')


def final_scores(net: torch.nn.Module) -> dict:
    return {name: score(net, json.loads(
        (ROOT / 'data/splits' / f'{name}.json').read_text())['configs'])
        for name in ('dev', 'test', 'ood')}


def save_checkpoint(net: torch.nn.Module, path: Path, **extra: object) -> None:
    with path.open('xb') as stream:
        torch.save(dict(model_state_dict=net.state_dict(), norm_params=net.norm_params,
                        **extra), stream)


def run_b1(prefix: Path) -> None:
    net = load_net()
    configs = json.loads((ROOT / 'data/splits/dev.json').read_text())['configs']
    start = time.perf_counter()
    result = fine_tune(net, configs)
    result['training_seconds'] = time.perf_counter() - start
    save_checkpoint(net, prefix.with_suffix('.pt'))
    start = time.perf_counter()
    result['scores'] = final_scores(net)
    result['scoring_seconds'] = time.perf_counter() - start
    write_result(prefix, result)


def write_result(prefix: Path, result: dict) -> None:
    text = json.dumps(result, indent=2, allow_nan=False)
    with prefix.with_suffix('.json').open('x') as stream:
        stream.write(text + '\n')
    print(text, flush=True)


def run_b2(prefix: Path, approved: bool, resume: Path | None) -> None:
    if resume and not approved:
        raise RuntimeError('resuming a timing checkpoint requires explicit user approval')
    start = time.perf_counter()
    rows, added = retraining_data()
    net = fresh_net()
    optimizer = torch.optim.Adam(net.parameters(), lr=0.001)
    completed = 0
    if resume:
        state = torch.load(resume, weights_only=False)
        net.load_state_dict(state['model_state_dict'])
        optimizer.load_state_dict(state['optimizer'])
        torch.set_rng_state(state['rng'])
        completed = state['epochs']
    print(json.dumps(dict(event='data_ready', rows=len(rows), added=len(added),
                          setup_seconds=time.perf_counter() - start)), flush=True)
    epoch_seconds = []
    for epoch in range(completed, 500):
        start = time.perf_counter()
        loss = train_epochs(net, rows, optimizer, epochs=1)[0]
        epoch_seconds.append(time.perf_counter() - start)
        print(json.dumps(dict(epoch=epoch + 1, loss=loss, seconds=epoch_seconds[-1])), flush=True)
        if epoch == 4:
            projected = project_runtime(sum(epoch_seconds), 5, 500)
            save_checkpoint(net, prefix.with_name(prefix.name + '-timing').with_suffix('.pt'),
                            optimizer=optimizer.state_dict(), rng=torch.get_rng_state(), epochs=5)
            print(json.dumps(dict(event='five_epoch_timing', seconds=sum(epoch_seconds),
                                  projected_seconds=projected)), flush=True)
            if projected > 3600 and not approved:
                print('STOP: projected runtime exceeds one hour; user approval required', flush=True)
                return
            check_runtime(projected, approved)
    save_checkpoint(net, prefix.with_suffix('.pt'))
    write_result(prefix, dict(epochs=500, seed=SEED, training_seconds=sum(epoch_seconds),
                              resumed_epochs=completed, scores=final_scores(net)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('arm', choices=('b1', 'b2'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--approved-over-hour', action='store_true')
    parser.add_argument('--resume', type=Path)
    args = parser.parse_args()
    for suffix in ('.pt', '.json'):
        if args.output.with_suffix(suffix).exists():
            parser.error('output already exists')
    torch.set_num_threads(1)
    if args.arm == 'b1':
        run_b1(args.output)
    else:
        run_b2(args.output, args.approved_over_hour, args.resume)


if __name__ == '__main__':
    main()
