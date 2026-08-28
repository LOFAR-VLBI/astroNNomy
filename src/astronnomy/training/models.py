import os
from pathlib import Path

from torch import nn, binary_cross_entropy_with_logits
import torch
from functools import partial
from torchvision import models

from .dino_model import DINOV2FeatureExtractor
from .dinov3_model import DINOV3FeatureExtractor

# DINOv3 can only be loaded from a local checkout: unlike DINOv2 its weights are access-gated,
# so torch.hub cannot fetch them from github. The code comes from the submodule, the weights
# are downloaded by hand, see the DINOv3 section of the README.
DINOV3_SUBMODULE = Path(__file__).resolve().parents[3] / "third_party" / "dinov3"
DINOV3_DOWNLOADS = "https://ai.meta.com/resources/models-and-libraries/dinov3-downloads/"


class ImagenetTransferLearning(nn.Module):
    def __init__(
        self,
        model_name: str = "resnet50",
        dropout_p: float = 0.25,
        use_compile: bool = True,
        lift: str = "stack",
        use_lora: bool = False,
        lora_alpha: float = 16.0,
        lora_rank: int = 16,
        tune_register_tokens: bool = False,
        tune_cls_token: bool = False,
        pos_embed: str = "pre-trained",
        dinov3_weights: str = None,
        **kwargs,
    ):
        super().__init__()

        get_classifier_f = partial(
            get_classifier, dropout_p=dropout_p, num_target_classes=1
        )

        # For saving in the state dict. dinov3_weights is deliberately absent: these kwargs end
        # up in the run directory name (get_logging_dir) and in the checkpoint, and a machine
        # specific path in either makes a mess.
        self.kwargs = {
            "model_name": model_name,
            "dropout_p": dropout_p,
            "use_compile": use_compile,
            "lift": lift,
            "use_lora": use_lora,
            "lora_rank": lora_rank,
            "lora_alpha": lora_alpha,
            "tune_register_tokens": tune_register_tokens,
            "tune_cls_token": tune_cls_token,
            "pos_embed": pos_embed,
        }

        if lift == "stack":
            self.lift = partial(torch.repeat_interleave, repeats=3, dim=1)
        elif lift == "conv":
            self.lift = nn.Conv2d(1, 3, 1)
        elif lift == "reinit_first":
            self.lift = nn.Identity()

        if model_name == "vit_l_16":
            assert tune_cls_token, "tune_cls_token must be True for ViT models"
            self.feature_extractor, num_features = init_vit(model_name)
            self.feature_extractor.eval()

            self.feature_extractor.heads = nn.Identity()

        elif "dinov2" in model_name:
            self.feature_extractor, num_features = init_dino(
                model_name,
                use_lora=use_lora,
                alpha=lora_alpha,
                rank=lora_rank,
            )
            if "zeros" in pos_embed:
                self.feature_extractor.encoder.pos_embed[:, 1:, :] = torch.zeros_like(
                    self.feature_extractor.encoder.pos_embed[:, 1:, :]
                )

            if "fine-tune" in pos_embed:
                self.feature_extractor.encoder.pos_embed.requires_grad_(True)
            if tune_register_tokens:
                self.feature_extractor.encoder.register_tokens.requires_grad_(True)
            if tune_cls_token:
                self.feature_extractor.encoder.cls_token.requires_grad_(True)

            if use_lora:
                self.feature_extractor.train()
            else:
                self.feature_extractor.eval()

        elif "dinov3" in model_name:
            self.feature_extractor, num_features = init_dinov3(
                model_name,
                use_lora=use_lora,
                alpha=lora_alpha,
                rank=lora_rank,
                weights=dinov3_weights,
            )
            if "zeros" in pos_embed:
                print("Warning: pos_embed config 'zeros' ignored for DINOv3 (uses RoPE positional encoding)")
            if "fine-tune" in pos_embed:
                print("Warning: pos_embed config 'fine-tune' ignored for DINOv3 (uses RoPE positional encoding)")

            if tune_register_tokens:
                if hasattr(self.feature_extractor.encoder, "storage_tokens"):
                    self.feature_extractor.encoder.storage_tokens.requires_grad_(True)
                elif hasattr(self.feature_extractor.encoder, "register_tokens"):
                    self.feature_extractor.encoder.register_tokens.requires_grad_(True)
            if tune_cls_token:
                self.feature_extractor.encoder.cls_token.requires_grad_(True)

            if use_lora:
                self.feature_extractor.train()
            else:
                self.feature_extractor.eval()

        else:
            self.feature_extractor, num_features = init_cnn(name=model_name, lift=lift)
            self.feature_extractor.eval()

        self.classifier = get_classifier_f(n_features=num_features)

        if use_compile:
            self.forward = torch.compile(model=self.forward, mode="reduce-overhead")

    def forward(self, x):
        x = self.lift(x)
        features = self.feature_extractor(x)
        return self.classifier(features)

    def step(self, inputs, targets, ratio=1):
        logits = self(inputs).flatten()

        loss = binary_cross_entropy_with_logits(
            logits, targets, pos_weight=torch.as_tensor(ratio)
        )

        return logits, loss

    def eval(self):
        self.classifier.eval()
        if ("dinov2" in self.kwargs["model_name"] or "dinov3" in self.kwargs["model_name"]) and self.kwargs["use_lora"]:
            self.feature_extractor.eval()

    def train(self):
        self.classifier.train()
        if ("dinov2" in self.kwargs["model_name"] or "dinov3" in self.kwargs["model_name"]) and self.kwargs["use_lora"]:
            self.feature_extractor.train()

    def finetuned_state_dict(self):
        """
        The subset of the state dict that training actually changed.

        Keys are filtered out of self.state_dict() rather than assembled by hand, so they
        always match what load_state_dict() expects. (They used to be built by string
        concatenation, which dropped the separator before the block index and left every
        LoRA tensor unloadable.)
        """
        kw = self.kwargs

        def is_tuned(key):
            if key.startswith(("classifier.", "lift.")):
                return True
            if kw["use_lora"] and "qkv.linear" in key:
                return True
            if kw["tune_cls_token"] and key.endswith(("cls_token", "class_token")):
                return True
            if kw["tune_register_tokens"] and key.endswith(
                ("storage_tokens", "register_tokens")
            ):
                return True
            if "fine-tune" in kw["pos_embed"] and key.endswith("pos_embed"):
                return True
            return False

        return {
            key: value for key, value in self.state_dict().items() if is_tuned(key)
        }


def init_vit(model_name):
    assert model_name == "vit_l_16"

    backbone = models.vit_l_16(weights="ViT_L_16_Weights.IMAGENET1K_SWAG_E2E_V1")
    for param in backbone.parameters():
        param.requires_grad_(False)

    backbone.class_token.requires_grad_(True)

    hidden_dim = backbone.heads[0].in_features

    del backbone.heads
    return backbone, hidden_dim


def init_dino(model_name, use_lora, rank=16, alpha=32):

    try:
        backbone = torch.hub.load("facebookresearch/dinov2", model_name)
    except RuntimeError as e:
         if "internet access is disabled" in str(e):
             print(f"Internet access is disabled. Trying to load model from local cache only.... Use `export TORCH_HUB_OFFLINE=1` if this fails")
             backbone = torch.hub.load(f"{torch.hub.get_dir()}/facebookresearch_dinov2_main", model_name, source='local')
             print("Loaded model from local cache.")
         else:
             raise

    hidden_dim = backbone.cls_token.shape[-1]
    classifier = nn.Identity()

    dino_lora = DINOV2FeatureExtractor(
        encoder=backbone,
        decoder=classifier,
        r=rank,
        use_lora=use_lora,
        alpha=alpha,
    )

    return dino_lora, hidden_dim


def resolve_dinov3_repo():
    """
    Locate the DINOv3 source checkout. Defaults to the bundled submodule; $DINOV3_REPO_DIR
    overrides it, for a non-editable install or a clone you are modifying.
    """
    repo = Path(os.environ.get("DINOV3_REPO_DIR") or DINOV3_SUBMODULE).expanduser()
    if not (repo / "hubconf.py").exists():
        raise FileNotFoundError(
            f"No DINOv3 checkout at '{repo}' (no hubconf.py). Run "
            "`git submodule update --init third_party/dinov3`, or point $DINOV3_REPO_DIR at "
            "an existing clone of https://github.com/facebookresearch/dinov3"
        )
    return str(repo)


def resolve_dinov3_weights(model_name, weights=None):
    """
    Locate the manually downloaded checkpoint for `model_name`.

    `weights` may be the .pth itself or a directory holding the downloads, in which case
    '<model_name>_*.pth' is matched inside it so the upstream hash suffix never has to be spelled
    out. $DINOV3_WEIGHTS takes over when the configured path does not exist, so a path saved in a
    checkpoint doesn't pin it to one machine.
    """
    candidates = [weights, os.environ.get("DINOV3_WEIGHTS")]
    for candidate in candidates:
        if not candidate:
            continue
        path = Path(candidate).expanduser()
        if not path.exists():
            continue
        if path.is_file():
            return str(path)

        pattern = f"{model_name}_*.pth"
        matches = sorted(path.glob(pattern))
        if len(matches) == 1:
            return str(matches[0])
        raise FileNotFoundError(
            f"Expected exactly one '{pattern}' in '{path}', found {len(matches)}"
            + (f": {[m.name for m in matches]}" if matches else f". Download it from {DINOV3_DOWNLOADS}")
        )

    raise FileNotFoundError(
        f"No DINOv3 weights for '{model_name}'. Its weights are access-gated: request them at "
        f"{DINOV3_DOWNLOADS}, download '{model_name}_pretrain_*.pth', and point either the "
        "'dinov3.weights' config key or $DINOV3_WEIGHTS at the file or its directory "
        f"(tried: {[c for c in candidates if c]})"
    )


def init_dinov3(model_name, use_lora, rank=16, alpha=32, weights=None):
    backbone = torch.hub.load(
        resolve_dinov3_repo(),
        model_name,
        source="local",
        weights=resolve_dinov3_weights(model_name, weights),
    )

    hidden_dim = backbone.cls_token.shape[-1]
    classifier = nn.Identity()

    dino3_lora = DINOV3FeatureExtractor(
        encoder=backbone,
        decoder=classifier,
        r=rank,
        use_lora=use_lora,
        alpha=alpha,
    )

    return dino3_lora, hidden_dim


def init_cnn(name: str, lift="stack"):
    # use partial to prevent loading all models at once
    model_map = {
        "resnet50": partial(models.resnet50, weights="DEFAULT"),
        "resnet152": partial(models.resnet152, weights="DEFAULT"),
        "resnext50_32x4d": partial(models.resnext50_32x4d, weights="DEFAULT"),
        "resnext101_64x4d": partial(models.resnext101_64x4d, weights="DEFAULT"),
        "efficientnet_v2_l": partial(models.efficientnet_v2_l, weights="DEFAULT"),
    }

    backbone = model_map[name]()

    feature_extractor = nn.Sequential(*list(backbone.children())[:-1])
    for param in feature_extractor.parameters():
        param.requires_grad_(False)

    if lift == "reinit_first":
        if name in ("resnet50", "resnet152", "resnext50_32x4d", "resnext101_64x4d"):
            conv = feature_extractor[0]
            new_conv = init_first_conv(conv)
            feature_extractor[0] = new_conv
            del conv
        elif name == "efficientnet_v2_l":
            conv = feature_extractor[0][0][0]
            new_conv = init_first_conv(conv)
            feature_extractor[0][0][0] = new_conv
            del conv

    num_out_features = (
        backbone.fc
        if name in ("resnet50", "resnet152", "resnext50_32x4d", "resnext101_64x4d")
        else backbone.classifier[-1]  # efficientnet
    ).in_features
    return feature_extractor, num_out_features


def init_first_conv(conv):
    kernel_size = conv.kernel_size
    stride = conv.stride
    padding = conv.padding
    bias = conv.bias
    out_channels = conv.out_channels
    return nn.Conv2d(
        in_channels=1,
        out_channels=out_channels,
        kernel_size=kernel_size,
        stride=stride,
        padding=padding,
        bias=bias,
    )


def get_classifier(dropout_p: float, n_features: int, num_target_classes: int):
    assert 0 <= dropout_p <= 1

    classifier = nn.Sequential(
        nn.Flatten(),
        nn.Dropout1d(p=dropout_p),
        nn.Linear(n_features, n_features),
        nn.ReLU(),
        nn.Linear(n_features, num_target_classes),
    )

    return classifier
