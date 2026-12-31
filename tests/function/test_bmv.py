import warnings

import torch
import pypose as pp


def test_bmv_out_view():
    mat = torch.tensor([[1., 2.], [3., 4.], [5., 6.]])
    vec = torch.tensor([2., -1.])
    buffer = torch.full((8,), -99.)
    out = buffer[1:7:2]

    with warnings.catch_warnings():
        warnings.simplefilter('error')
        result = pp.bmv(mat, vec, out=out)

    assert result is out
    assert out.stride() == (2,)
    torch.testing.assert_close(buffer, torch.tensor([-99., 0., -99., 2., -99., 4., -99., -99.]))


def test_bmv_out_transposed_batch():
    mat = torch.randn(4, 1, 3, 2)
    vec = torch.randn(5, 2)
    out = torch.empty(3, 4, 5).permute(1, 2, 0)
    strides = out.stride()

    pp.bmv(mat, vec, out=out)

    assert out.stride() == strides
    torch.testing.assert_close(out, pp.bmv(mat, vec))


def test_bmv_out_is_resized():
    mat = torch.randn(3, 2)
    vec = torch.randn(2)
    out = torch.empty(0)

    result = pp.bmv(mat, vec, out=out)

    assert result.shape == (3,)
    torch.testing.assert_close(out, pp.bmv(mat, vec))
