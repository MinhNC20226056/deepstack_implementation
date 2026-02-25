# DeepStack Gemma-3 VL

Fine-tuning [Gemma-3 4B Vision-Language](https://huggingface.co/unsloth/gemma-3-4b-it-unsloth-bnb-4bit) with **DeepStack** — a technique that injects intermediate vision features from multiple layers of the vision encoder into the text decoder, giving the language model richer visual context beyond just the last vision-tower output.

---

## What is DeepStack?

Standard vision-language models project only the **final** hidden state of the vision encoder into the text space. DeepStack extends this by:

1. Sampling hidden states from **multiple intermediate layers** of the vision encoder (e.g., layers 6, 12, 18).
2. Projecting each sampled state down to the text hidden dimension via a lightweight `DeepStackProjector` (AvgPool → RMSNorm → Linear).
3. **Adding** the projected features to the text decoder's hidden states at chosen decoder layers via forward hooks — without breaking the normal KV-cache generation flow.

The result is a decoder that "sees" the image at multiple levels of visual abstraction.

---

## Project Structure

```
deepstack_implementation/
│
├── deepstack_modules.py   # Neural network components
│                          #   RMSNormDeepStack, DeepStackProjector, WrapperForDeepStack
│
├── model_setup.py         # Model loading & configuration
│                          #   load_model(), load_deepstack_weights(), freeze_except_deepstack()
│
├── deepstack_patch.py     # Forward-pass patching
│                          #   patch_deepstack_generate(), get_hf_and_core()
│
├── dataset.py             # VisText data pipeline
│                          #   load_vistext_json(), build_multitask_sft_lists(), VisionMessagesDataset
│
├── train.py               # Training utilities
│                          #   build_trainer(), SaveDeepStackCallback, run_training(), clear_gpu_memory()
│
├── inference.py           # Generation / evaluation
│                          #   test_generate_on_dataset()
│
└── main.py                # Entry point — wires everything together
```

---

## Dataset: VisText

The project trains on the **[VisText](https://huggingface.co/datasets/ducdepzaixyz/vistext-dataset)** chart-captioning dataset. Three task types are supported:

| Task | Input | Target |
|---|---|---|
| `caption_L1` | Chart image (± datatable) | Structural caption (chart type, axes, ranges) |
| `caption_L2L3` | Chart image (± datatable) | Trend/statistics caption (key trends, values) |
| `datatable_generation` | Chart image | Linearized data table |

Each sample is formatted as a two-turn chat (`user` → `assistant`) compatible with Gemma's chat template.

---

## Architecture Details

### DeepStack Projector

```
vision hidden state (B, N, Hv)
        │
   AvgPool2d  →  flatten  →  (B, M, Hv)    # spatial pooling
        │
   RMSNorm (Hv)
        │
   Linear (Hv → Htext, no bias)
        │
   deep tokens (B, M, Htext)
```

- `N` = `patches_per_image²` — raw patch tokens from the vision encoder  
- `M` = `tokens_per_image` — pooled tokens (e.g. 256)  
- `Hv` = vision hidden size (e.g. 1152)  
- `Htext` = text hidden size (e.g. 2048)

### Injection via Forward Hooks

During the **prefill step** only:
- Standard image features (from the HF multi-modal projector) replace image-token positions in `inputs_embeds` as normal.
- For each `(vision_layer, injected_decoder_layer)` pair, a temporary forward hook **adds** the corresponding deep tokens to the decoder hidden states at image-token positions.
- Hooks are removed immediately after the prefill forward call, so KV-cache decode steps are completely unaffected.

---

## Training Setup

| Parameter | Value |
|---|---|
| Base model | `unsloth/gemma-3-4b-it-unsloth-bnb-4bit` |
| Quantization | 4-bit (bitsandbytes) |
| LoRA rank | 8 |
| LoRA alpha | 8 |
| Optimizer | AdamW 8-bit |
| Batch size | 1 (× 8 gradient accumulation = effective 8) |
| Max steps | 3 000 |
| LR schedule | Cosine with 5 warmup steps |
| Trainable params | DeepStack projectors only (LoRA weights are frozen) |
| Vision encoder | Frozen during DeepStack training |

**Sampled vision layers:** `[6, 12, 18]`  
**Injected decoder layers:** `[1, 2, 3]`

---

## Quick Start

### 1. Install dependencies

```bash
pip install unsloth trl transformers peft bitsandbytes Pillow
```

### 2. Configure paths in `main.py`

```python
# Set to None to start fresh (new LoRA adapters), or point to a checkpoint to resume
CKPT = "/path/to/checkpoint-2500"   # or None

TRAIN_JSON = "/path/to/data_train.json"
VAL_JSON   = "/path/to/data_validation.json"
IMAGE_ROOT = "/path/to/images/"
```

### 3. Run training

```bash
python main.py
```

### 4. Run inference on a validation sample

```python
from inference import test_generate_on_dataset

test_generate_on_dataset(base_model, processor, val_ds, idx=0)
```

---

## Checkpoint Format

Each saved checkpoint directory contains:

```
outputs/checkpoint-<step>/
├── adapter_config.json          # LoRA adapter config (saved by HF/Unsloth)
├── adapter_model.safetensors    # LoRA weights
└── deepstack_projectors.pt      # DeepStack projector weights (state_dict)
```

The `SaveDeepStackCallback` in `train.py` handles saving `deepstack_projectors.pt` automatically alongside each HF checkpoint.

---

## Resuming vs. Fresh Training

| `CKPT` value | Behaviour |
|---|---|
| Path to checkpoint | Loads existing LoRA + DeepStack weights; resumes from that step |
| `None` | Initialises fresh LoRA adapters via `FastVisionModel.get_peft_model`; trains from scratch |

---

## Key Files Reference

| File | Key symbols |
|---|---|
| `deepstack_modules.py` | `RMSNormDeepStack`, `DeepStackProjector`, `WrapperForDeepStack` |
| `model_setup.py` | `load_model`, `load_deepstack_weights`, `freeze_except_deepstack` |
| `deepstack_patch.py` | `patch_deepstack_generate`, `get_hf_and_core`, `get_image_placeholders_mask` |
| `dataset.py` | `build_multitask_sft_lists`, `VisionMessagesDataset` |
| `train.py` | `build_trainer`, `SaveDeepStackCallback`, `run_training`, `clear_gpu_memory` |
| `inference.py` | `test_generate_on_dataset` |
| `main.py` | End-to-end orchestration |
