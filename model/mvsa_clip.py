"""MVSA-CLIP for image-level detection and pixel-level localization."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .ccdpl import CCDPL, HybridPrompt
from .msa import MSA
from .mwc import MWC


class Projection(nn.Module):
    """Project a global embedding or a sequence of patch representations."""

    def __init__(self, in_dim, out_dim, count, *, spatial=False):
        super().__init__()
        self.head = nn.ModuleList([nn.Linear(in_dim, out_dim) for _ in range(count)])
        if spatial:
            # Keep the original registration name for checkpoint compatibility.
            self.MSW = nn.ModuleList([MWC(out_dim) for _ in range(count)])

    def forward(self, tokens):
        if hasattr(self, "MSW"):
            return [mwc(head(level[:, 1:])) for mwc, head, level in zip(self.MSW, self.head, tokens)]
        return torch.stack([head(tokens) for head in self.head], dim=1)


class MVSAClip(nn.Module):
    """Adapt ViT-L/14 using image-conditioned prompts and four visual depths."""

    def __init__(self, backbone, image_size=518):
        super().__init__()
        self.backbone = backbone
        self.image_size = image_size
        self.output_layers = (6, 12, 18, 24)
        visual_dim, text_dim = backbone.visual.proj.shape
        self.ccdpl = CCDPL()
        self.visual_prompter = HybridPrompt(visual_dim)
        self.text_prompter = HybridPrompt(text_dim)
        self.cls_token_layer = Projection(text_dim, text_dim, 1)
        self.dynamic_visual_prompt_generator = Projection(text_dim, visual_dim, 5)
        self.dynamic_text_prompt_generator = Projection(text_dim, text_dim, 5)
        self.fusion = MSA(visual_dim)
        self.patch_token_layer = Projection(visual_dim, text_dim, 3, spatial=True)

    def encode_image(self, image, dynamic):
        visual = self.backbone.visual
        x = visual.conv1(image).flatten(2).permute(0, 2, 1)
        cls = visual.class_embedding.to(x.dtype).expand(x.shape[0], 1, -1)
        x = torch.cat([cls, x], dim=1) + visual.positional_embedding.to(x.dtype)
        x = visual.ln_pre(visual.patch_dropout(x)).permute(1, 0, 2)
        levels = []
        for index, block in enumerate(visual.transformer.resblocks):
            x = self.visual_prompter(x, index, dynamic)
            x, _ = block(x)
            if index + 1 in self.output_layers:
                levels.append(x[:-self.visual_prompter.length].permute(1, 0, 2))
        return visual.ln_post(x[0]) @ visual.proj, levels

    def encode_text(self, text, dynamic):
        clip = self.backbone
        dtype = clip.transformer.get_cast_dtype()
        x = clip.token_embedding(text).to(dtype) + clip.positional_embedding.to(dtype)
        x = x.permute(1, 0, 2)
        for index, block in enumerate(clip.transformer.resblocks):
            x = self.text_prompter(x, index, dynamic, text=True)
            x, _ = block(x, attn_mask=clip.attn_mask)
        x = clip.ln_final(x.permute(1, 0, 2))
        return x[torch.arange(len(text), device=text.device), text.argmax(dim=-1)] @ clip.text_projection

    @torch.cuda.amp.autocast()
    def forward(self, image, category, aggregation=True):
        if image.shape[0] != 1:
            raise ValueError("Image-conditioned text prompts require batch size one.")
        with torch.no_grad():
            embedding, _ = self.backbone.visual(image, self.output_layers)
        visual_context = self.dynamic_visual_prompt_generator(embedding)
        text_context = self.dynamic_text_prompt_generator(embedding)
        pooled, levels = self.encode_image(image, visual_context)
        text = self.ccdpl(lambda tokens: self.encode_text(tokens, text_context), category, image.device)
        patches = self.patch_token_layer(self.fusion(levels))
        global_feature = self.cls_token_layer(pooled)[:, 0]
        global_feature = global_feature / global_feature.norm(dim=-1, keepdim=True)
        scores = (100.0 * global_feature.unsqueeze(1) @ text).squeeze(1).softmax(dim=1)

        maps = []
        for feature in patches:
            feature = feature / feature.norm(dim=-1, keepdim=True)
            logits = 100.0 * feature @ text
            side = math.isqrt(logits.shape[1])
            logits = logits.permute(0, 2, 1).reshape(1, 2, side, side)
            maps.append(F.interpolate(logits, size=self.image_size, mode="bilinear", align_corners=True))

        # Train each projection independently and average logits during evaluation.
        if not aggregation:
            return [logits.softmax(dim=1) for logits in maps], scores
        probabilities = torch.stack(maps, dim=1).mean(dim=1).softmax(dim=1)
        return (probabilities[:, 1] + 1 - probabilities[:, 0]) / 2, scores[:, 1]
