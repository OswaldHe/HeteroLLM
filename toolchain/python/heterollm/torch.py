"""PyTorch wrapper for integrating HeteroLLM into a serving framework (Fig. 4).

    class HLAttention(nn.Module):           # in the model code (e.g. vLLM)
        def __init__(self, **args):
            self.m = hl.load("dsa")
            self.m.read_memory(args)
        def forward(self, **args):
            return self.m.forward(args)

`HLModule` is that wrapper: the same class serves every method by changing the
pipeline name passed to `hl.load`.
"""
from __future__ import annotations

import torch

import heterollm as hl


class HLModule(torch.nn.Module):
    def __init__(self, pipeline: str, **load_kwargs):
        super().__init__()
        self.m = hl.load(pipeline, **load_kwargs)

    def read_memory(self, *memory: torch.Tensor):
        self.m.read_memory(*memory)

    def forward(self, *inputs: torch.Tensor):
        device = inputs[0].device if inputs else torch.device("cpu")
        out = self.m.forward(tuple(inputs))
        if isinstance(out, tuple):
            return tuple(torch.from_numpy(o).to(device) for o in out)
        return torch.from_numpy(out).to(device)
