import pytest
import torch

import pypose as pp
from pypose.lietensor.basics import vec2skew
from pypose.lietensor.operation import so3_Jl, se3_Jl, se3_Jl_inv, se3_adj


ANGLES = [0.0, 1e-12, 1e-10, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 3e-3,
          1e-2, 3e-2, 0.1, 0.3, 1.0, 3.0]


def _twists(dtype):
    # Fixed directions scaled to the rotation angles above, translations of order one.
    generator = torch.Generator().manual_seed(0)
    tau = torch.randn(len(ANGLES), 4, 3, generator=generator, dtype=torch.float64)
    phi = torch.randn(len(ANGLES), 4, 3, generator=generator, dtype=torch.float64)
    phi = phi / phi.norm(dim=-1, keepdim=True)
    phi = phi * torch.tensor(ANGLES, dtype=torch.float64).view(-1, 1, 1)
    return torch.cat([tau, phi], dim=-1).to(dtype)


def _reference_Jl(ad: torch.Tensor) -> torch.Tensor:
    # Jl = sum_k ad^k / (k+1)! is the upper-right block of exp([[ad, I], [0, 0]]).
    n = ad.shape[-1]
    block = torch.zeros(ad.shape[:-2] + (2 * n, 2 * n), dtype=torch.float64)
    block[..., :n, :n] = ad.double()
    block[..., :n, n:] = torch.eye(n, dtype=torch.float64)
    return torch.linalg.matrix_exp(block)[..., :n, n:]


@pytest.mark.parametrize("dtype,atol", [(torch.float32, 2e-6), (torch.float64, 1e-13)])
def test_so3_Jl_small_angles(dtype, atol):
    phi = _twists(dtype)[..., 3:]
    expected = _reference_Jl(vec2skew(phi)).to(dtype)
    torch.testing.assert_close(so3_Jl(phi), expected, atol=atol, rtol=0)


@pytest.mark.parametrize("dtype,atol", [(torch.float32, 2e-5), (torch.float64, 1e-12)])
def test_se3_Jl_small_angles(dtype, atol):
    x = _twists(dtype)
    expected = _reference_Jl(se3_adj(x))
    torch.testing.assert_close(se3_Jl(x), expected.to(dtype), atol=atol, rtol=0)
    expected_inv = torch.linalg.inv(expected).to(dtype)
    torch.testing.assert_close(se3_Jl_inv(x), expected_inv, atol=atol, rtol=0)


@pytest.mark.parametrize("dtype,atol", [(torch.float32, 5e-6), (torch.float64, 1e-13)])
def test_se3_exp_log_small_angles(dtype, atol):
    x = _twists(dtype)
    T = pp.se3(x).Exp()

    generator = torch.zeros(x.shape[:-1] + (4, 4), dtype=torch.float64)
    generator[..., :3, :3] = vec2skew(x[..., 3:].double())
    generator[..., :3, 3] = x[..., :3].double()
    expected = torch.linalg.matrix_exp(generator)[..., :3, 3].to(dtype)

    torch.testing.assert_close(T.translation(), expected, atol=atol, rtol=0)
    torch.testing.assert_close(T.Log().tensor(), x, atol=atol, rtol=0)
