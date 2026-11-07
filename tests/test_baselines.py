"""Baseline contracts: real gradient updates, frozen scoring and retrain gate."""
import importlib.util

import numpy as np
import pytest
import torch

from src.harness import load_net, reconstruction_errors, sample_configs, score


def baseline_module():
    assert importlib.util.find_spec("src.baselines"), "baseline implementation missing"
    from src import baselines
    return baselines


def test_physics_loss_matches_numpy_reconstruction_and_has_gradients():
    b = baseline_module()
    net = load_net()
    configs = sample_configs(8, 123)
    errors = np.array([reconstruction_errors(c, net.predict(
        c['K2'], c['G2'], c['ki'], c['mi'], c['km'], c['mm'], c['f'], c['R']))
        for c in configs])
    loss = b.physics_loss(net, b.inputs(configs))
    assert loss.item() == pytest.approx(
        np.mean(1.5 * errors[:, 0] ** 2 + errors[:, 1] ** 2) / 2.5, rel=1e-3)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all()
               for p in net.parameters())
    assert sum(p.grad.abs().sum() for p in net.parameters()) > 0


def test_b1_counts_baseline_stops_on_three_ties_and_exports_final_state():
    b = baseline_module()
    torch.set_num_threads(1)
    configs = sample_configs(8, 123)
    net = load_net()
    initial = {k: v.clone() for k, v in net.state_dict().items()}
    result = b.fine_tune(net, configs, lr=0.0)
    assert result['steps'] == 3
    assert result['stop_reason'] == 'stagnation'
    assert len(result['history']) == 4
    assert result['history'][-1]['score'] == score(net, configs)
    assert all(torch.equal(v, initial[k]) for k, v in net.state_dict().items())
    net = load_net()
    result = b.fine_tune(net, configs)
    assert 1 <= result['steps'] <= 49
    assert len(result['history']) == result['steps'] + 1
    assert any(not torch.equal(v, initial[k]) for k, v in net.state_dict().items())
    assert result['history'][-1]['score'] == score(net, configs)


def test_b2_adds_independent_region_samples_and_trains_fresh_network():
    b = baseline_module()
    torch.set_num_threads(1)
    rows, added = b.retraining_data(n_added=8)
    assert rows.shape == (50008, 8)
    assert len(added) == 8
    assert torch.equal(rows[-8:], b.inputs(added))
    frozen = sample_configs(500, 7) + sample_configs(500, 42) + sample_configs(200, 11, 'ood')
    assert not {c['ki'] for c in added} & {c['ki'] for c in frozen}
    assert all(0.1 <= c['f'] <= 0.5 and 0.2 <= c['mi'] <= 25 for c in added)
    net = b.fresh_net()
    original = load_net()
    for key in original.norm_params:
        np.testing.assert_array_equal(net.norm_params[key], original.norm_params[key])
    assert any(not torch.equal(v, original.state_dict()[k])
               for k, v in net.state_dict().items())
    before = {k: v.clone() for k, v in net.state_dict().items()}
    optimizer = torch.optim.Adam(net.parameters(), lr=0.001)
    losses = b.train_epochs(net, rows[-8:], optimizer, epochs=2, batch_size=3)
    assert len(losses) == 2 and np.isfinite(losses).all()
    assert any(not torch.equal(v, before[k]) for k, v in net.state_dict().items())


def test_b2_projection_requires_approval_above_one_hour():
    b = baseline_module()
    assert b.project_runtime(20, measured_epochs=5, total_epochs=500) == 2000
    b.check_runtime(3600, approved=False)
    with pytest.raises(RuntimeError, match='approval'):
        b.check_runtime(3600.01, approved=False)
    b.check_runtime(7200, approved=True)


def test_b2_resume_cannot_bypass_runtime_approval(tmp_path):
    b = baseline_module()
    with pytest.raises(RuntimeError, match='approval'):
        b.run_b2(tmp_path / 'out', approved=False, resume=tmp_path / 'timing.pt')
