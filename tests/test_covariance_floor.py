"""Regression tests for both branches of the regularized covariance operators."""
import torch

from tucip.kernels import fused_geom_scalars, fused_spd3x3_solve_logdet_tr


def _reference(s, d):
    # Adjugate by Cayley-Hamilton, independent of the production cross-product formula.
    t = s.diagonal(dim1=-2, dim2=-1).sum(-1)
    sq = s @ s
    c = (t.square() - sq.diagonal(dim1=-2, dim2=-1).sum(-1)) / 2
    adj = sq - t[:, None, None] * s + c[:, None, None] * torch.eye(3, dtype=s.dtype, device=s.device)
    det = (s[:, 0] * adj[:, :, 0]).sum(-1).clamp_min(1e-8)
    return (adj @ d.unsqueeze(-1)).squeeze(-1) / det[:, None], det.log(), t


def _check(device, dtype):
    torch.manual_seed(34)
    # One ordinary SPD, one below the floor, one rank deficient, one nonsymmetric.
    s = torch.tensor([[[4., .2, 0.], [.2, 3., .1], [0., .1, 5.]],
                      [[1., .1, 0.], [.1, 1., .3], [0., .3, 1.]],
                      [[1., 0., 0.], [0., 2., 0.], [0., 0., 0.]],
                      [[.4, -.2, .1], [.1, .5, .2], [.2, .3, .7]]],
                     device=device, dtype=dtype).mul_(1e-3).requires_grad_()
    d = torch.randn_like(s[:, 0], requires_grad=True)
    m = torch.randn_like(d, requires_grad=True)
    inputs = (s, d, m)

    def evaluate(outputs, weights, directions):
        first = torch.autograd.grad(outputs, inputs, weights, create_graph=True)
        second = torch.autograd.grad(first, inputs + weights, directions)
        return (*outputs, *first, *second)

    p, logdet, trace = _reference(s, d)
    ref = (p, logdet, trace, torch.stack([trace, logdet, (d - m).square().sum(-1)], -1))
    actual = (*fused_spd3x3_solve_logdet_tr(s, d), fused_geom_scalars(d, m, s))
    weights = tuple(torch.randn_like(x, requires_grad=True) for x in ref)
    directions = tuple(torch.randn_like(x) for x in inputs)
    tol = 5e-5 if dtype == torch.float32 else 1e-10
    for a, b in zip(evaluate(actual, weights, directions), evaluate(ref, weights, directions)):
        torch.testing.assert_close(a, b, rtol=tol, atol=tol)


def test_regularized_covariance_derivatives():
    _check('cpu', torch.float64)
    if torch.cuda.is_available():
        _check('cuda', torch.float32)


def test_floor_finite_differences():
    torch.manual_seed(76)
    s = torch.diag(torch.tensor([1e-7, .1, .1], dtype=torch.float64)).unsqueeze(0).requires_grad_()
    d = torch.tensor([[.06, -.04, .02]], dtype=s.dtype, requires_grad=True)
    p, logdet, _ = fused_spd3x3_solve_logdet_tr(s, d)
    assert torch.autograd.grad(logdet.sum(), s, retain_graph=True)[0].count_nonzero() == 0
    assert torch.autograd.grad(p.sum(), s)[0].count_nonzero() > 0
    assert torch.autograd.gradcheck(fused_spd3x3_solve_logdet_tr, (s, d), eps=1e-8, atol=1e-3)
    assert torch.autograd.gradgradcheck(fused_spd3x3_solve_logdet_tr, (s, d), eps=1e-8, atol=1e-3)
