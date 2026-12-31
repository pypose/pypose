import math

import pytest
import torch

import pypose as pp
from pypose.lietensor.basics import vec2skew
from pypose.lietensor.operation import sim3_Jl, sim3_Jl_inv

TOL = {torch.float32: 1e-5, torch.float64: 1e-10}
THETAS = [0.0, 1e-6, 0.5, 2.0, 3.0, math.pi - 1e-3]
SIGMAS = [0.0, 0.3, -2.0, 3.0]
TAUS = [1.0, 10.0]


def _hat(x):
    M = torch.zeros(x.shape[:-1] + (4, 4), dtype=x.dtype)
    M[..., :3, :3] = vec2skew(x[..., 3:6]) + x[..., 6:7, None] * torch.eye(3, dtype=x.dtype)
    M[..., :3, 3] = x[..., :3]
    return M


def _vee(M):
    A = M[..., :3, :3]
    phi = torch.stack([A[..., 2, 1] - A[..., 1, 2], A[..., 0, 2] - A[..., 2, 0],
                       A[..., 1, 0] - A[..., 0, 1]], dim=-1) / 2
    sigma = A.diagonal(dim1=-2, dim2=-1).sum(-1, keepdim=True) / 3
    return torch.cat([M[..., :3, 3], phi, sigma], dim=-1)


def _reference_jl(x):
    """Left Jacobian from autograd through the 4x4 matrix exponential, in float64.

    Column i is vee(d exp(hat(x)) / dx_i @ exp(-hat(x))). It uses neither the adjoint
    nor the series of pypose.
    """
    x = x.double()
    dE = torch.autograd.functional.jacobian(lambda z: torch.linalg.matrix_exp(_hat(z)), x)
    Einv = torch.linalg.matrix_exp(-_hat(x))
    return torch.stack([_vee(dE[..., i] @ Einv) for i in range(7)], dim=-1)


def _cases():
    g = torch.Generator().manual_seed(0)
    rows = []
    for theta in THETAS:
        for sigma in SIGMAS:
            for tau in TAUS:
                v = torch.randn(7, generator=g, dtype=torch.float64)
                axis = v[3:6] / v[3:6].norm()
                rows.append(torch.cat([v[:3] / v[:3].norm() * tau, axis * theta,
                                       torch.tensor([sigma], dtype=torch.float64)]))
    return torch.stack(rows)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_sim3_left_jacobian_and_inverse_match_matrix_exp(dtype):
    x = _cases()
    ref = torch.stack([_reference_jl(xi) for xi in x])
    tol = TOL[dtype]
    scale = ref.abs().amax(dim=(-2, -1), keepdim=True)
    jl = sim3_Jl(x.to(dtype)).double()
    assert ((jl - ref).abs() / scale).max() < tol
    eye = torch.eye(7, dtype=torch.float64)
    prod = sim3_Jl_inv(x.to(dtype)).double() @ ref
    assert (prod - eye).abs().amax(dim=(-2, -1)).max() < tol * ref.abs().amax() * 10


@pytest.mark.parametrize("x", [
    [0.5, -0.2, 0.3, 0.0, 0.0, 1.0, 0.0],
    [0.5, -0.2, 0.3, 0.0, 0.0, 3.0, 0.0],
    [0.5, -0.2, 0.3, 0.0, 0.0, 0.0, 3.0],
    [0.5, -0.2, 0.3, 0.0, 0.0, 0.0, -3.0],
])
def test_sim3_log_exp_gradient_is_identity(x):
    x = torch.tensor(x, dtype=torch.float64)
    J = torch.autograd.functional.jacobian(lambda z: pp.sim3(z).Exp().Log().tensor(), x)
    torch.testing.assert_close(J, torch.eye(7, dtype=torch.float64), atol=1e-10, rtol=0)


def test_sim3_jinvp_matches_reference():
    x = _cases()
    p = torch.randn(x.shape[0], 7, generator=torch.Generator().manual_seed(1),
                    dtype=torch.float64)
    X = pp.sim3(x).Exp()
    actual = X.Jinvp(pp.sim3(p)).tensor()
    ref = torch.stack([_reference_jl(xi) for xi in X.Log().tensor()])
    expected = torch.linalg.solve(ref, p.unsqueeze(-1)).squeeze(-1)
    torch.testing.assert_close(actual, expected, atol=1e-8, rtol=1e-8)


def test_sim3_exp_act_gradcheck_at_large_rotation():
    p = torch.randn(4, 3, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    x = torch.tensor([0.5, -0.2, 0.3, 0.0, 0.0, 2.0, 0.5], dtype=torch.float64,
                     requires_grad=True)
    assert torch.autograd.gradcheck(lambda z: pp.sim3(z).Exp().Act(p), (x,))
