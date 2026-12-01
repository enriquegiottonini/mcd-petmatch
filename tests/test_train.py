from types import SimpleNamespace

import numpy as np
import pytest

from petmatch.splits import split_val

torch = pytest.importorskip("torch")

from petmatch.model import EmbeddingNet, checkpoint_digest, load_checkpoint, save_checkpoint  # noqa: E402
from petmatch.train import ArcFace, augment, lr_lambda  # noqa: E402


class TinyBackbone(torch.nn.Module):
    """Mimics the parts of a HF DINOv2 that EmbeddingNet touches."""

    def __init__(self, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.config = SimpleNamespace(hidden_size=8)
        self.embed = torch.nn.Linear(12, 8)
        self.encoder = torch.nn.Module()
        self.encoder.layer = torch.nn.ModuleList(torch.nn.Linear(8, 8) for _ in range(3))
        self.layernorm = torch.nn.LayerNorm(8)

    def forward(self, pixel_values):
        h = self.embed(pixel_values)
        for layer in self.encoder.layer:
            h = torch.relu(layer(h))
        return SimpleNamespace(last_hidden_state=self.layernorm(h))


def _pixels(n=6, seed=1):
    return torch.randn(n, 5, 12, generator=torch.Generator().manual_seed(seed))


# --- model --------------------------------------------------------------------------------
def test_only_last_blocks_and_layernorm_are_trainable():
    net = EmbeddingNet(TinyBackbone(), unfrozen_blocks=2)
    trainable = {n for n, p in net.named_parameters() if p.requires_grad}
    assert trainable == {
        "backbone.encoder.layer.1.weight", "backbone.encoder.layer.1.bias",
        "backbone.encoder.layer.2.weight", "backbone.encoder.layer.2.bias",
        "backbone.layernorm.weight", "backbone.layernorm.bias",
    }


def test_zero_unfrozen_blocks_freezes_everything():
    net = EmbeddingNet(TinyBackbone(), unfrozen_blocks=0)
    assert not any(p.requires_grad for p in net.parameters())


def test_embeddings_are_unit_norm_with_and_without_projection():
    for emb_dim, expected in [(None, 16), (4, 4)]:
        net = EmbeddingNet(TinyBackbone(), 1, emb_dim)
        out = net(_pixels())
        assert out.shape == (6, expected) == (6, net.out_dim)
        assert torch.allclose(out.norm(dim=1), torch.ones(6), atol=1e-5)


def test_checkpoint_roundtrip_reproduces_embeddings(tmp_path):
    base_a = TinyBackbone(seed=0)
    net = EmbeddingNet(base_a, unfrozen_blocks=2, emb_dim=4)
    opt = torch.optim.SGD([p for p in net.parameters() if p.requires_grad], lr=0.5)
    for _ in range(3):  # change the trainable weights
        opt.zero_grad()
        net(_pixels()).pow(2).sum().backward()
        opt.step()
    save_checkpoint(tmp_path / "m.pt", "tiny", net, epoch=3)

    ckpt = load_checkpoint(tmp_path / "m.pt")
    fresh = EmbeddingNet(TinyBackbone(seed=0), ckpt["unfrozen_blocks"], ckpt["emb_dim"])
    fresh.load_trainable(ckpt["state"])
    assert torch.allclose(net(_pixels()), fresh(_pixels()), atol=1e-6)
    assert len(checkpoint_digest(tmp_path / "m.pt")) == 8


def test_load_trainable_rejects_foreign_or_incomplete_state():
    net = EmbeddingNet(TinyBackbone(), 1)
    with pytest.raises(ValueError, match="lacks"):
        net.load_trainable({"nonsense": torch.zeros(1)})
    with pytest.raises(ValueError, match="missing"):
        net.load_trainable({})


# --- loss ---------------------------------------------------------------------------------
def test_arcface_loss_decreases_when_fitting_a_tiny_dataset():
    torch.manual_seed(0)
    net = EmbeddingNet(TinyBackbone(), unfrozen_blocks=3, emb_dim=8)
    arc = ArcFace(net.out_dim, n_classes=3, scale=10.0, margin=0.2)
    x, y = _pixels(12), torch.tensor([0, 1, 2] * 4)
    opt = torch.optim.Adam(
        [p for p in list(net.parameters()) + list(arc.parameters()) if p.requires_grad], lr=0.05
    )
    first = arc(net(x), y).item()
    for _ in range(60):
        opt.zero_grad()
        loss = arc(net(x), y)
        loss.backward()
        opt.step()
    assert loss.item() < 0.5 * first


def test_margin_makes_the_loss_harder():
    raw = torch.randn(10, 8, generator=torch.Generator().manual_seed(3))
    emb = torch.nn.functional.normalize(raw, dim=1)
    y = torch.arange(10) % 4
    plain, strict = ArcFace(8, 4, margin=0.0), ArcFace(8, 4, margin=0.5)
    strict.weight.data = plain.weight.data.clone()
    assert strict(emb, y) > plain(emb, y)


# --- schedule, augmentation, splits ---------------------------------------------------------
def test_lr_schedule_warms_up_then_decays():
    f = lr_lambda(total_steps=100, warmup_frac=0.1)
    assert f(0) < f(9) <= 1.0
    assert f(10) == pytest.approx(1.0)
    assert f(99) < 0.01


def test_augment_is_seeded_and_keeps_size():
    from PIL import Image

    img = Image.fromarray(np.random.default_rng(0).integers(0, 255, (32, 32, 3), dtype=np.uint8))
    a = augment(img, np.random.default_rng(5), p_perturb=1.0)
    b = augment(img, np.random.default_rng(5), p_perturb=1.0)
    assert a.size == img.size and np.array_equal(np.asarray(a), np.asarray(b))


def test_split_val_is_disjoint_deterministic_and_nonempty():
    ids = [f"d{i}" for i in range(100)]
    tr, va = split_val(ids, 0.1, seed=3)
    assert len(va) == 10 and not set(tr) & set(va) and set(tr) | set(va) == set(ids)
    assert (tr, va) == split_val(ids, 0.1, seed=3)
    assert len(split_val(ids[:3], 0.01, seed=0)[1]) == 1
