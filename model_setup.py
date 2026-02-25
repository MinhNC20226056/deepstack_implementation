# model_setup.py
# Loads the base Gemma-3 VL model, attaches the LoRA checkpoint,
# configures model settings, and attaches DeepStack projectors.

import os
import torch
from unsloth import FastVisionModel
from peft import PeftModel

from deepstack_modules import WrapperForDeepStack

# ── environment tweaks ──────────────────────────────────────────────────────
os.environ["TARGET_GB"] = "0.08"   # controls fused CE buffer size

# ── paths ───────────────────────────────────────────────────────────────────
MODEL_ID = "unsloth/gemma-3-4b-it-unsloth-bnb-4bit"
CKPT     = "/kaggle/input/notebooks/nguyencongminh/gemma3-deepstack/outputs/checkpoint-2500"

# ── DeepStack configuration ─────────────────────────────────────────────────
VISION_LAYERS   = [6, 12, 18]   # which vision hidden states to sample
INJECTED_LAYERS = [1, 2, 3]     # which text decoder layers to inject into


def load_model(model_id=MODEL_ID, ckpt=CKPT):
    """Load base model + LoRA checkpoint, apply DeepStack projectors."""

    # 1) Load base vision-language model
    base_model, processor = FastVisionModel.from_pretrained(
        model_id,
        load_in_4bit=True,
        use_gradient_checkpointing="unsloth",
    )

    # 2) Load LoRA weights — either from an existing checkpoint or initialise fresh
    if ckpt:
        base_model = PeftModel.from_pretrained(base_model, ckpt, is_trainable=True)
    else:
        base_model = FastVisionModel.get_peft_model(
            base_model,
            finetune_vision_layers=True,
            finetune_language_layers=True,
            finetune_attention_modules=True,
            finetune_mlp_modules=True,
            r=8,
            lora_alpha=8,
            lora_dropout=0,
            bias="none",
            random_state=3407,
            use_rslora=False,
            loftq_config=None,
            target_modules=[
                "q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj",
            ],
        )

    # 3) Disable caching and hidden-state output (not needed during training)
    base_model.config.output_hidden_states = False
    base_model.config.use_cache = False
    base_model.config.text_config.use_cache = False

    # 4) Build the DeepStack wrapper config from the loaded model
    model_config = base_model.config
    ds_config = {
        "in_dim":          model_config.vision_config.hidden_size,
        "out_dim":         model_config.text_config.hidden_size,
        "eps":             1e-6,
        "image_size":      model_config.vision_config.image_size,
        "patch_size":      model_config.vision_config.patch_size,
        "tokens_per_image": model_config.mm_tokens_per_image,
        "vocab_size":      model_config.text_config.vocab_size,
    }

    wrapper = WrapperForDeepStack(ds_config, VISION_LAYERS, INJECTED_LAYERS)

    # 5) Navigate to the multimodal core and attach projectors
    peft = base_model
    hf   = peft.base_model.model           # Gemma3ForConditionalGeneration
    core = hf.model                        # Gemma3Model (multimodal core)

    core = wrapper.apply_to(core)

    # 6) Move projectors to float32 on the same device as the model
    core.deepstack_projectors = core.deepstack_projectors.to(
        dtype=torch.float32,
        device=next(core.parameters()).device,
    )

    base_model = peft
    return base_model, processor


def load_deepstack_weights(base_model, ckpt=CKPT):
    """Load previously saved DeepStack projector weights from a checkpoint."""
    deepstack_path = os.path.join(ckpt, "deepstack_projectors.pt")
    assert os.path.exists(deepstack_path), f"Missing {deepstack_path}"

    hf   = base_model.base_model.model if hasattr(base_model, "base_model") else base_model
    core = hf.model if hasattr(hf, "model") else hf

    state_dict = torch.load(deepstack_path, map_location="cpu")
    missing, unexpected = core.deepstack_projectors.load_state_dict(state_dict, strict=True)
    print("Loaded DeepStack params from:", deepstack_path)


def freeze_except_deepstack(base_model):
    """Freeze all parameters except the DeepStack projectors."""
    for _, p in base_model.named_parameters():
        p.requires_grad = False

    found = False
    for name, module in base_model.named_modules():
        if name.endswith("deepstack_projectors"):
            for p in module.parameters():
                p.requires_grad = True
            print("Unfroze:", name)
            found = True

    if not found:
        raise RuntimeError("deepstack_projectors not found in model.named_modules()")
