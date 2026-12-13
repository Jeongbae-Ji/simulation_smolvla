import os; HOME = os.path.expanduser('~')  # paths below assume ~/vla_lab_runs, ~/datasets, ~/lightwheel_rby1_transfer
"""Experiment 7 wrapper: identical to vla_lab/scripts/train_smolvla.py, plus ONE change —
the SigLIP vision encoder of SmolVLM is trainable. The language model and connector stay frozen
(train_expert_only=True keeps them frozen); the action expert trains as before.
Usage: run_python.sh train_vision.py --max-vram-gb 7.0 -- <lerobot-train args>"""
import runpy, sys
from lerobot.policies.smolvla import smolvlm_with_expert as M

_orig = M.SmolVLMWithExpertModel.set_requires_grad
def set_requires_grad(self):
    _orig(self)
    vm = self.get_vlm_model().vision_model
    for p in vm.parameters():
        p.requires_grad = True
    n_v = sum(p.numel() for p in vm.parameters())
    n_t = sum(p.numel() for p in self.parameters() if p.requires_grad)
    print(f"[expB] vision encoder trainable: {n_v/1e6:.1f}M params; total trainable in model: {n_t/1e6:.1f}M", flush=True)
M.SmolVLMWithExpertModel.set_requires_grad = set_requires_grad

_orig_train = M.SmolVLMWithExpertModel.train
def train(self, mode=True):
    _orig_train(self, mode)
    self.get_vlm_model().vision_model.train(mode)  # vision encoder follows train/eval mode like the expert
    return self
M.SmolVLMWithExpertModel.train = train

# Memory only (does not change the math): recompute vision-encoder layer activations in backward
# instead of storing them (per-layer, non-reentrant checkpointing).
import torch
from torch.utils.checkpoint import checkpoint
from transformers.modeling_outputs import BaseModelOutput
from transformers.models.smolvlm import modeling_smolvlm as V
def enc_forward(self, inputs_embeds, attention_mask=None):
    h = inputs_embeds
    for layer in self.layers:
        if torch.is_grad_enabled() and h.requires_grad or (torch.is_grad_enabled() and any(p.requires_grad for p in layer.parameters())):
            h = checkpoint(layer, h, attention_mask, use_reentrant=False)
        else:
            h = layer(h, attention_mask)
    return BaseModelOutput(last_hidden_state=h)
V.SmolVLMEncoder.forward = enc_forward

# Same for the joint VLM+expert attention layers (memory only).
_orig_attn = M.SmolVLMWithExpertModel.forward_attn_layer
def forward_attn_layer(self, *args, **kw):
    if torch.is_grad_enabled() and self.training:
        return checkpoint(_orig_attn, self, *args, use_reentrant=False, **kw)
    return _orig_attn(self, *args, **kw)
M.SmolVLMWithExpertModel.forward_attn_layer = forward_attn_layer

sys.argv = [sys.argv[0].replace('train_vision.py', 'train_smolvla.py'), *sys.argv[1:]]
runpy.run_path(HOME+'/lightwheel_rby1_transfer/vla_lab/scripts/train_smolvla.py', run_name='__main__')
