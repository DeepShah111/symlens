import torch, pytest
from symlens.symmetry import GROUPS, apply_g, invert_g, rotate_disc, FrameAveraged, disc_mask

def test_group_roundtrip():
    x = torch.randn(2, 3, 17, 17)
    for name, els in GROUPS.items():
        for g in els:
            assert torch.equal(invert_g(apply_g(x, g), g), x), (name, g)

def test_rotate_disc_matches_rot90_on_masked_input():
    for size in (64, 65):
        x = torch.randn(2, 1, size, size)
        m = disc_mask(size)
        xm = x * m
        for k in (1, 2, 3):
            a = rotate_disc(x, 90.0 * k)
            b = torch.rot90(xm, k, dims=[2, 3])
            assert (a - b).abs().max() < 1e-4, (size, k)

def test_frame_average_is_exactly_invariant_for_any_backbone():
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Conv2d(1, 4, 5, padding=2), torch.nn.ReLU(),
                              torch.nn.AdaptiveAvgPool2d(2), torch.nn.Flatten(), torch.nn.Linear(16, 3)).eval()
    raw = lambda x: net(x)
    x = torch.randn(3, 1, 33, 33)
    assert (raw(x) - raw(torch.rot90(x, 1, dims=[2, 3]))).abs().max() > 1e-3   # raw net is NOT invariant
    for reduce in ("logits", "probs"):
        for group in ("C4", "D4"):
            f = FrameAveraged(net, group, reduce).eval()
            ref = f(x)
            for g in GROUPS[group][1:]:
                assert (ref - f(apply_g(x, g))).abs().max() < 1e-5, (reduce, group, g)
