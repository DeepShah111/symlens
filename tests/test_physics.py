import torch
from symlens.physics import azimuthal_mean, physics_channels, angular_harmonics
from symlens.symmetry import GROUPS, apply_g

def test_azimuthal_mean_invariant_under_D4_any_size():
    for size in (64, 65):
        x = torch.randn(2, 1, size, size)
        a = azimuthal_mean(x)
        for g in GROUPS["D4"]:
            assert (azimuthal_mean(apply_g(x, g)) - a).abs().max() < 1e-5, (size, g)

def test_azimuthal_mean_of_symmetric_image_is_identity():
    c = 32.0
    yy, xx = torch.meshgrid(torch.arange(65.), torch.arange(65.), indexing="ij")
    ring = torch.round(torch.sqrt((yy - c) ** 2 + (xx - c) ** 2))
    img = torch.exp(-((ring - 20) / 3) ** 2)[None, None]
    assert (azimuthal_mean(img) - img).abs().max() < 1e-5
    res = physics_channels(img)[:, 2]
    assert res.abs().max() < 1e-5

def test_residual_is_covariant_and_channels_shape():
    x = torch.randn(2, 1, 65, 65)
    ch = physics_channels(x)
    assert ch.shape == (2, 3, 65, 65)
    g = (1, False)
    ch_g = physics_channels(apply_g(x, g))
    assert (ch_g[:, 2:] - apply_g(ch[:, 2:], g)).abs().max() < 1e-5
    assert (ch_g[:, 1:2] - ch[:, 1:2]).abs().max() < 1e-5

def test_angular_harmonics_invariant_to_right_angle_rotation():
    x = torch.randn(2, 1, 65, 65)
    res = physics_channels(x)[:, 2:]
    f0 = angular_harmonics(res)
    f1 = angular_harmonics(torch.rot90(res, 1, dims=[2, 3]))
    assert torch.allclose(f0, f1, atol=1e-4)
