import pytest
import torch

import pypose as pp
from pypose.lietensor.basics import vec2skew
from pypose.lietensor.operation import rxso3_Ws


def _reference_ws(x: torch.Tensor) -> torch.Tensor:
    phi = x[..., :3].double()
    sigma = x[..., 3].double()
    eye = torch.eye(3, dtype=torch.float64, device=x.device)
    M = vec2skew(phi) + sigma.unsqueeze(-1).unsqueeze(-1) * eye
    block = torch.zeros(x.shape[:-1] + (6, 6), dtype=torch.float64, device=x.device)
    block[..., :3, :3] = M
    block[..., :3, 3:] = eye
    return torch.linalg.matrix_exp(block)[..., :3, 3:]


@pytest.mark.parametrize("dtype,atol,rtol", [
    (torch.float32, 1e-5, 1e-5),
    (torch.float64, 1e-12, 1e-12),
])
def test_rxso3_ws_matches_matrix_exp_across_regimes(dtype, atol, rtol):
    eps = torch.finfo(dtype).eps
    cases = [
        [0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.5 * eps],
        [0.9 * eps, 0.0, 0.0, 1.5 * eps],
        [0.9 * eps, 0.0, 0.0, 2.0 * eps],
        [0.5 * eps, -0.4 * eps, 0.0, -1.5 * eps],
        [2.0 * eps, 0.0, 0.0, 0.0],
        [2.0 * eps, 0.0, 0.0, 1.5 * eps],
        [1e-4, 0.0, 0.0, 2.0],
        [0.0, 1e-3, -1e-3, -2.0],
        [0.3, -0.4, 0.5, 0.0],
        [0.3, -0.4, 0.5, 1.2],
        [0.3, -0.4, 0.5, -1.2],
    ]
    x = torch.tensor(cases, dtype=dtype)
    actual = rxso3_Ws(x)
    expected = _reference_ws(x).to(dtype)
    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)


@pytest.mark.parametrize("dtype,atol,rtol", [
    (torch.float32, 1e-5, 1e-5),
    (torch.float64, 1e-12, 1e-12),
])
def test_sim3_exp_log_small_rotation_and_scale(dtype, atol, rtol):
    eps = torch.finfo(dtype).eps
    xi = pp.sim3(torch.tensor([
        [1.0, 2.0, 3.0, 0.9 * eps, 0.0, 0.0, 2.0 * eps],
        [1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 1.5 * eps],
        [1.0, 2.0, 3.0, 2.0 * eps, 0.0, 0.0, 0.0],
        [1.0, -2.0, 0.5, 0.9 * eps, 0.0, 0.0, 1.5],
    ], dtype=dtype))
    T = xi.Exp()

    phi = xi.tensor()[..., 3:6].double()
    sigma = xi.tensor()[..., 6].double()
    tau = xi.tensor()[..., :3].double()
    gen = torch.zeros(xi.shape[:-1] + (4, 4), dtype=torch.float64)
    gen[..., :3, :3] = vec2skew(phi) + sigma.unsqueeze(-1).unsqueeze(-1) * torch.eye(3, dtype=torch.float64)
    gen[..., :3, 3] = tau
    expected_t = torch.linalg.matrix_exp(gen)[..., :3, 3].to(dtype)

    torch.testing.assert_close(T.translation(), expected_t, atol=atol, rtol=rtol)
    torch.testing.assert_close(T.Log().tensor(), xi.tensor(), atol=atol, rtol=rtol)


@pytest.mark.parametrize("shape", [(4,), (2, 3, 4), (0, 4)])
def test_rxso3_ws_shapes(shape):
    x = torch.randn(shape, dtype=torch.float64)
    ws = rxso3_Ws(x)
    assert ws.shape == shape[:-1] + (3, 3)
    if x.numel() > 0:
        torch.testing.assert_close(ws, _reference_ws(x), atol=1e-12, rtol=1e-12)
