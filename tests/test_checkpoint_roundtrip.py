"""
The finetuned checkpoint must round-trip: everything saved has to load back.

This is the test that was missing when LoRA keys were assembled by hand - they were saved
under names no module could claim, load_state_dict(strict=False) dropped all 48 of them
without a word, and because the LoRA B matrices are zero-initialised a badly loaded model
is numerically identical to a fresh one. Perturbing the trainable weights before saving is
what makes the failure visible.
"""

import os

# dinov2's attention picks its backend at import time; the CPU path needs the fallback.
os.environ.setdefault("XFORMERS_DISABLED", "1")

import tempfile

import torch

from astronnomy.training.models import ImagenetTransferLearning
from astronnomy.training.utils import migrate_legacy_keys

KWARGS = dict(
    model_name="dinov2_vitb14_reg",
    dropout_p=0.1,
    use_compile=False,
    lift="stack",
    use_lora=True,
    lora_alpha=64,
    lora_rank=32,
    tune_register_tokens=True,
    tune_cls_token=True,
    pos_embed="pre-trained",
)


def perturbed_model():
    model = ImagenetTransferLearning(**KWARGS)
    with torch.no_grad():
        for param in model.parameters():
            if param.requires_grad:
                param.normal_(std=0.02)
    return model


def test_finetuned_state_dict_round_trips():
    model = perturbed_model()
    state_dict = model.finetuned_state_dict()
    assert any("qkv.linear" in key for key in state_dict), "no LoRA tensors were saved"

    reloaded = ImagenetTransferLearning(**KWARGS)
    result = reloaded.load_state_dict(state_dict, strict=False)
    assert result.unexpected_keys == [], result.unexpected_keys

    for key, saved in state_dict.items():
        assert torch.equal(reloaded.state_dict()[key], saved), key


def test_reloaded_model_gives_the_same_output():
    model = perturbed_model()
    reloaded = ImagenetTransferLearning(**KWARGS)
    reloaded.load_state_dict(model.finetuned_state_dict(), strict=False)
    # note: ImagenetTransferLearning.eval() overrides nn.Module.eval() and returns None,
    # so it cannot be chained
    model.eval()
    reloaded.eval()

    x = torch.rand(1, 1, 224, 224)
    with torch.no_grad():
        assert torch.allclose(model(x), reloaded(x), atol=1e-5)


def test_legacy_keys_are_migrated():
    legacy = {"feature_extractor.encoder.blocks0.attn.qkv.linear_a_q.weight": torch.zeros(1)}
    assert list(migrate_legacy_keys(legacy)) == [
        "feature_extractor.encoder.blocks.0.attn.qkv.linear_a_q.weight"
    ]


def test_unexpected_keys_are_not_silently_dropped():
    from astronnomy.training.utils import load_checkpoint, save_checkpoint
    from argparse import Namespace

    tmp_path = tempfile.mkdtemp()
    model = perturbed_model()
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=1e-4
    )
    config = Namespace(model=dict(KWARGS), optimizer={"lr": 1e-4})
    path = save_checkpoint(
        logging_dir=str(tmp_path), model=model, optimizer=optimizer,
        global_step=1, config=config,
    )

    checkpoint = torch.load(path, weights_only=False, map_location="cpu")
    checkpoint["model_state_dict"]["feature_extractor.nonexistent_module.weight"] = torch.zeros(1)
    torch.save(checkpoint, path)

    try:
        load_checkpoint(path, device="cpu")
    except RuntimeError as error:
        assert "matched nothing" in str(error), error
    else:
        raise AssertionError("an unloadable key was accepted silently")


if __name__ == "__main__":
    for name, fn in sorted(list(globals().items())):
        if name.startswith("test_"):
            fn()
            print(f"  PASS  {name}")
    print("all checkpoint round-trip tests passed")
