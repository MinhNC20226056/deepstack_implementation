# deepstack_modules.py
# DeepStack neural network components: RMSNorm, Projector, and Wrapper.

import torch
import torch.nn as nn


class RMSNormDeepStack(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-06):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).sqrt()
        y = (x / rms) * self.weight
        return y


class DeepStackProjector(nn.Module):
    def __init__(self, in_dim, out_dim, eps, image_size, patch_size, tokens_per_image):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim

        self.deepstack_rms = RMSNormDeepStack(in_dim, eps)
        self.deepstack_linear_proj = nn.Linear(in_dim, out_dim, bias=False)

        self.patches_per_image = int(image_size // patch_size)
        self.tokens_per_side = int(tokens_per_image ** 0.5)

        assert self.tokens_per_side * self.tokens_per_side == tokens_per_image, \
            "tokens_per_image must be a perfect square (e.g., 256, 144, 196)."
        assert self.patches_per_image % self.tokens_per_side == 0, \
            "patches_per_image must be divisible by tokens_per_side."

        self.kernel_size = self.patches_per_image // self.tokens_per_side
        self.avg_pool = nn.AvgPool2d(kernel_size=self.kernel_size, stride=self.kernel_size)

    def forward(self, vision_outputs: torch.Tensor):
        B, N, Hv = vision_outputs.shape
        assert Hv == self.in_dim, f"Hv={Hv} != in_dim={self.in_dim}"
        assert N == self.patches_per_image * self.patches_per_image, \
            f"N={N} != P*P={self.patches_per_image*self.patches_per_image} (did you include CLS/register tokens?)"

        x = vision_outputs.transpose(1, 2).reshape(
            B, Hv, self.patches_per_image, self.patches_per_image
        ).contiguous()
        x = self.avg_pool(x).flatten(2).transpose(1, 2)   # (B, M, Hv)

        x = self.deepstack_rms(x)
        x = self.deepstack_linear_proj(x)                 # (B, M, out_dim)
        return x.type_as(vision_outputs)


class WrapperForDeepStack(nn.Module):
    """Attaches DeepStack projectors and layer indices to the multimodal core."""

    def __init__(self, config, vision_layers, injected_layers):
        super().__init__()
        self.config = config
        self.vision_layers = vision_layers
        self.injected_layers = injected_layers
        self.vocab_size = self.config['vocab_size']
        self.deepstack_projectors = nn.ModuleList([
            DeepStackProjector(
                in_dim=self.config["in_dim"],
                out_dim=self.config["out_dim"],
                eps=self.config["eps"],
                image_size=self.config["image_size"],
                patch_size=self.config["patch_size"],
                tokens_per_image=self.config["tokens_per_image"],
            )
            for _ in range(len(self.vision_layers))
        ])

    def apply_to(self, model):
        model.vision_layers = self.vision_layers
        model.injected_layers = self.injected_layers
        model.deepstack_projectors = self.deepstack_projectors
        model.vocab_size = self.vocab_size
        return model
