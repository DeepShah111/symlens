import torch, pytest
from symlens.models import make_backbone, EquivariantNet
from symlens.symmetry import GROUPS, apply_g
from symlens.explain import attention_rollout, gradcam, input_gradient_saliency

pytest.importorskip("escnn")

@pytest.mark.parametrize("n_rot,refl", [(4, False), (8, False), (4, True)])
def test_equivariant_net_exact_at_odd_size(n_rot, refl):
    torch.manual_seed(0)
    m = EquivariantNet(num_classes=3, n_rot=n_rot, reflections=refl, widths=(4, 8)).eval()
    x = torch.randn(2, 1, 65, 65)
    ref = m(x)
    els = GROUPS["D4"] if refl else GROUPS["C4"]
    for g in els[1:]:
        assert (ref - m(apply_g(x, g))).abs().max() < 1e-4, (n_rot, refl, g)

def test_equivariant_net_even_size_is_not_exact():
    torch.manual_seed(0)
    m = EquivariantNet(num_classes=3, n_rot=4, widths=(4, 8)).eval()
    x = torch.randn(2, 1, 64, 64)
    try:
        d = (m(x) - m(torch.rot90(x, 1, dims=[2, 3]))).abs().max().item()
    except Exception:
        return
    assert d > 1e-4          # documents WHY the odd-size rule exists

def test_rollout_matches_pytorch_attention_and_shape():
    from torchvision.models import vit_b_16
    torch.manual_seed(0)
    m = vit_b_16(weights=None).eval()
    x = torch.randn(1, 3, 224, 224)
    r = attention_rollout(m, x)
    assert r.shape == (1, 14, 14) and r.min() >= 0 and r.max() <= 1 + 1e-6
    # first-layer attention equals PyTorch's own
    blk = m.encoder.layers[0].self_attention
    ref = {}
    orig = blk.forward
    def fwd(*a, **k):
        k["need_weights"] = True; k["average_attn_weights"] = True
        o, w = orig(*a, **k); ref["w"] = w.detach(); return o, w
    blk.forward = fwd
    from symlens.explain import _head_mean_attention
    got = {}
    h = blk.register_forward_hook(lambda mod, i, o: got.__setitem__("a", _head_mean_attention(mod, i[0])))
    with torch.no_grad(): m(x)
    h.remove()
    assert (got["a"] - ref["w"]).abs().max() < 1e-6

def test_gradcam_and_saliency_shapes():
    torch.manual_seed(0)
    m = make_backbone("resnet18", in_chans=3, num_classes=3).eval()
    x = torch.randn(2, 3, 64, 64)
    cam = gradcam(m, m.layer4, x)
    assert cam.shape == (2, 64, 64) and cam.min() >= 0 and cam.max() <= 1 + 1e-6
    sal = input_gradient_saliency(m, x)
    assert sal.shape == (2, 64, 64)
