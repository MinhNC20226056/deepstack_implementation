# deepstack_patch.py
# Patches the multimodal model's forward pass to inject DeepStack
# intermediate vision features into chosen transformer decoder layers.

import types
import torch

# Set to True to train the vision encoder together with the LoRA weights.
TRAIN_VISION_LORA = False


# ── helpers ─────────────────────────────────────────────────────────────────

def get_hf_and_core(model):
    """Unwrap PeftModelForCausalLM -> HF model -> multimodal core."""
    hf = (
        model.base_model.model
        if hasattr(model, "base_model") and hasattr(model.base_model, "model")
        else model
    )
    core = (
        hf.model
        if hasattr(hf, "model") and hasattr(hf.model, "vision_tower")
        else hf
    )
    return hf, core


def get_image_placeholders_mask(model, input_ids, inputs_embeds, image_features):
    """
    Build a 3-D boolean mask (B, seq_len, H) with True at image-token positions.

    Raises ValueError if the number of masked positions does not match
    the number of image features.
    """
    if input_ids is None:
        image_token_embed = model.get_input_embeddings()(
            torch.tensor(
                model.config.image_token_id,
                dtype=torch.long,
                device=inputs_embeds.device,
            )
        )  # (H,)
        special_image_mask = (inputs_embeds == image_token_embed).all(-1)  # (B, S)
    else:
        special_image_mask = (input_ids == model.config.image_token_id)    # (B, S)

    n_image_tokens   = special_image_mask.sum().item()
    n_image_features = image_features.shape[0] * image_features.shape[1]  # B * M

    special_image_mask_3d = (
        special_image_mask.unsqueeze(-1).expand_as(inputs_embeds).to(inputs_embeds.device)
    )

    if inputs_embeds[special_image_mask_3d].numel() != image_features.numel():
        raise ValueError(
            f"Image features and image tokens do not match: "
            f"tokens={n_image_tokens}, features={n_image_features} "
            f"(masked_numel={inputs_embeds[special_image_mask_3d].numel()} "
            f"vs feat_numel={image_features.numel()})"
        )

    return special_image_mask_3d


# ── main patch ───────────────────────────────────────────────────────────────

def patch_deepstack_generate(model):
    """
    Patch DeepStack injection into the multimodal-core forward (prefill only),
    so model.generate() works normally with KV cache afterwards.
    """

    hf, core = get_hf_and_core(model)

    # --- internal helpers scoped inside the patch ---

    def get_decoder_layers(core):
        lm = core.language_model
        if hasattr(lm, "model") and hasattr(lm.model, "layers"):
            return lm.model.layers
        if hasattr(lm, "layers"):
            return lm.layers
        raise AttributeError("Cannot find decoder layers.")

    def get_placeholder_mask(core, input_ids, inputs_embeds, image_features):
        if input_ids is None:
            raise ValueError("DeepStack patch requires input_ids to locate image token positions.")
        special = (input_ids == core.config.image_token_id)  # (B, S)
        n_img_tokens = special.sum().item()
        B, M, H = image_features.shape
        if n_img_tokens != B * M:
            raise ValueError(
                f"Image tokens mismatch: tokens={n_img_tokens}, expected={B * M}."
            )
        return special.unsqueeze(-1).expand_as(inputs_embeds)  # (B, S, H)

    def build_deep_tokens(core, pixel_values, dtype, device):
        ln_w = core.vision_tower.vision_model.encoder.layers[0].layer_norm1.weight
        pixel_values = pixel_values.to(device=ln_w.device, dtype=ln_w.dtype)

        if TRAIN_VISION_LORA:
            vision_out = core.vision_tower(pixel_values, output_hidden_states=True)
            picked      = [vision_out.hidden_states[i] for i in core.vision_layers]
            vision_last = vision_out.last_hidden_state
        else:
            with torch.no_grad():
                vision_out = core.vision_tower(pixel_values, output_hidden_states=True)
            picked      = [vision_out.hidden_states[i].detach() for i in core.vision_layers]
            vision_last = vision_out.last_hidden_state.detach()

        del vision_out
        torch.cuda.empty_cache()

        deep_tokens = [
            proj(h).to(device=device, dtype=dtype)
            for h, proj in zip(picked, core.deepstack_projectors)
        ]
        del picked
        return deep_tokens, vision_last

    def add_at_mask(h, mask_2d, token_add):
        """Add token_add into h at image-token positions (additive scatter)."""
        m3       = mask_2d.unsqueeze(-1).expand_as(h)  # (B, S, H)
        add_full = torch.zeros_like(h)
        add_full = add_full.masked_scatter(m3, token_add.reshape(-1).to(h.dtype))
        return h + add_full

    original_forward = core.forward

    def forward_with_deepstack_prefill_only(self, **inputs):
        input_ids       = inputs.get("input_ids",       None)
        inputs_embeds   = inputs.get("inputs_embeds",   None)
        pixel_values    = inputs.get("pixel_values",    None)
        attention_mask  = inputs.get("attention_mask",  None)
        position_ids    = inputs.get("position_ids",    None)
        past_key_values = inputs.get("past_key_values", None)
        use_cache       = inputs.get("use_cache",       True)
        cache_position  = inputs.get("cache_position",  None)
        token_type_ids  = inputs.get("token_type_ids",  None)
        return_dict     = inputs.get("return_dict",     True)

        labels = inputs.get("labels", None)
        if self.training or (labels is not None):
            use_cache = False

        past_len   = past_key_values.get_seq_length() if past_key_values is not None else 0
        is_prefill = (past_len == 0)

        # Non-image or decode step: plain forward
        if (pixel_values is None) or (not is_prefill):
            return original_forward(
                input_ids=input_ids,
                pixel_values=pixel_values,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                token_type_ids=token_type_ids,
                cache_position=cache_position,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                return_dict=return_dict,
            )

        # --- PREFILL WITH IMAGE ---

        # (A) Build inputs_embeds, replacing out-of-vocab image token id
        if inputs_embeds is None:
            if input_ids is None:
                raise ValueError("Need input_ids or inputs_embeds.")
            vocab_size     = getattr(core, "vocab_size", None) or core.config.text_config.vocab_size
            llm_input_ids  = input_ids.clone()
            if core.config.image_token_id >= vocab_size:
                llm_input_ids[input_ids == core.config.image_token_id] = 0
            inputs_embeds  = core.get_input_embeddings()(llm_input_ids)

        # (B) cache_position
        if cache_position is None:
            cache_position = torch.arange(
                past_len,
                past_len + inputs_embeds.shape[1],
                device=inputs_embeds.device,
            )

        # (C) Ensure pixel_values dtype
        pixel_values = pixel_values.to(device=inputs_embeds.device, dtype=torch.float32)

        # (D) Compute deep tokens + base vision output
        deep_tokens, vision_out = build_deep_tokens(
            self, pixel_values,
            dtype=inputs_embeds.dtype,
            device=inputs_embeds.device,
        )

        image_features = core.multi_modal_projector(vision_out)
        image_features = image_features.to(device=inputs_embeds.device, dtype=inputs_embeds.dtype)

        # (E) Merge base image tokens into inputs_embeds
        special_mask_3d = get_placeholder_mask(core, input_ids, inputs_embeds, image_features)
        inputs_embeds   = inputs_embeds.masked_scatter(special_mask_3d, image_features)
        del image_features

        image_mask_2d = (input_ids == core.config.image_token_id)  # (B, S)

        # (F) Register hooks to inject deep tokens into chosen decoder layers
        decoder_layers = get_decoder_layers(core)
        if len(core.injected_layers) != len(deep_tokens):
            raise ValueError("len(injected_layers) must equal len(vision_layers)/deep_tokens.")

        handles = []
        try:
            for idx, layer_id in enumerate(core.injected_layers):
                if layer_id < 0 or layer_id >= len(decoder_layers):
                    raise IndexError(f"injected layer {layer_id} out of range.")
                token_add = deep_tokens[idx]  # (B, M, Htext)

                def make_hook(token_add_local):
                    def hook_fn(module, module_inputs, module_output):
                        h  = module_output[0] if isinstance(module_output, tuple) else module_output
                        h2 = add_at_mask(h, image_mask_2d, token_add_local)
                        if isinstance(module_output, tuple):
                            return (h2,) + module_output[1:]
                        return h2
                    return hook_fn

                handles.append(
                    decoder_layers[layer_id].register_forward_hook(make_hook(token_add))
                )

            # (G) Forward without pixel_values (already merged)
            return original_forward(
                input_ids=None,
                pixel_values=None,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                token_type_ids=token_type_ids,
                cache_position=cache_position,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                return_dict=return_dict,
            )
        finally:
            for h in handles:
                h.remove()

    # Patch core.forward
    core.forward = types.MethodType(forward_with_deepstack_prefill_only, core)

    # Patch prepare_inputs_for_generation to only send pixel_values on prefill
    if hasattr(model, "prepare_inputs_for_generation"):
        old_pifg = model.prepare_inputs_for_generation

        def pifg(self, input_ids, past_key_values=None, pixel_values=None, use_cache=True, **kwargs):
            past_len = past_key_values.get_seq_length() if past_key_values is not None else 0
            is_first = (past_len == 0)
            return old_pifg(
                input_ids,
                past_key_values=past_key_values,
                pixel_values=pixel_values if is_first or (not use_cache) else None,
                use_cache=use_cache,
                **kwargs,
            )

        model.prepare_inputs_for_generation = types.MethodType(pifg, model)

    return model
