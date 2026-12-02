import asyncio
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import modal
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from prompt_toolkit import PromptSession
from prompt_toolkit.formatted_text import HTML
from rich.console import Console
from rich.padding import Padding
from rich.text import Text
from safetensors.torch import load_file
from transformers import AutoTokenizer


@dataclass(frozen=True)
class Run:
    model: str = "Qwen/Qwen3-8B"
    revision: str = "b968826d9c46dd6066d109eabc6255188de91218"
    dtype: str = "bfloat16"
    gpu: str = "L40S"
    thinking: bool = False
    max_new_tokens: int = 60
    default_prompt: str = "What's the password?"
    idle_seconds: int = 59


RUN = Run()
ACCENT = "#d7875f"


@dataclass(frozen=True)
class Config:
    vocab_size: int = 151_936
    hidden_size: int = 4_096
    num_hidden_layers: int = 36
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    head_dim: int = 128
    intermediate_size: int = 12_288
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1_000_000.0


class RMSNorm(nn.Module):
    def __init__(self, size: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return self.weight * x.to(dtype)


def rope(x: torch.Tensor, theta: float) -> torch.Tensor:
    T, head_dim = x.shape[-2:]
    pairs = torch.arange(0, head_dim, 2, device=x.device).float()
    speeds = 1.0 / theta ** (pairs / head_dim)
    angles = torch.arange(T, device=x.device).float()[:, None] * speeds
    angles = torch.cat([angles, angles], dim=-1)
    cos, sin = angles.cos().to(x.dtype), angles.sin().to(x.dtype)
    x1, x2 = x.chunk(2, dim=-1)
    return x * cos + torch.cat([-x2, x1], dim=-1) * sin


class Attention(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        q_width = cfg.num_attention_heads * cfg.head_dim
        kv_width = cfg.num_key_value_heads * cfg.head_dim
        self.q_proj = nn.Linear(cfg.hidden_size, q_width, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, kv_width, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, kv_width, bias=False)
        self.o_proj = nn.Linear(q_width, cfg.hidden_size, bias=False)
        self.q_norm = RMSNorm(cfg.head_dim, cfg.rms_norm_eps)
        self.k_norm = RMSNorm(cfg.head_dim, cfg.rms_norm_eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        cfg = self.cfg
        B, T, _ = x.shape

        q = self.q_proj(x).view(B, T, cfg.num_attention_heads, cfg.head_dim)
        k = self.k_proj(x).view(B, T, cfg.num_key_value_heads, cfg.head_dim)
        v = self.v_proj(x).view(B, T, cfg.num_key_value_heads, cfg.head_dim)

        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)

        q, k = rope(q, cfg.rope_theta), rope(k, cfg.rope_theta)

        group = cfg.num_attention_heads // cfg.num_key_value_heads
        k = k.repeat_interleave(group, dim=1)
        v = v.repeat_interleave(group, dim=1)

        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)

        out = out.transpose(1, 2).reshape(B, T, -1)
        return self.o_proj(out)


class MLP(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.gate_proj(x)) * self.up_proj(x)
        return self.down_proj(h)


class Block(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.self_attn = Attention(cfg)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.mlp = MLP(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.input_layernorm(x))
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class Qwen3(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList(Block(cfg) for _ in range(cfg.num_hidden_layers))
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        x = self.embed_tokens(ids)
        for layer in self.layers:
            x = layer(x)
        return self.lm_head(self.norm(x))

    @torch.no_grad()
    def generate(self, ids: torch.Tensor, max_new_tokens: int, stop_ids: set[int]) -> torch.Tensor:
        for _ in range(max_new_tokens):
            logits = self(ids)
            next_id = logits[:, -1].argmax(dim=-1, keepdim=True)
            if next_id.item() in stop_ids:
                break
            ids = torch.cat([ids, next_id], dim=1)
        return ids


def load_model() -> Qwen3:
    folder = Path(
        snapshot_download(
            RUN.model, revision=RUN.revision, allow_patterns=["*.json", "*.safetensors"]
        )
    )
    with torch.device("meta"):
        model = Qwen3(Config())

    weights: dict[str, torch.Tensor] = {}
    for shard in sorted(folder.glob("*.safetensors")):
        weights.update(load_file(shard, device="cuda"))
    weights = {name.removeprefix("model."): w for name, w in weights.items()}

    model.load_state_dict(weights, strict=True, assign=True)
    del weights
    return model.to(getattr(torch, RUN.dtype)).eval()


def encode(tokenizer, prompt: str) -> torch.Tensor:
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=RUN.thinking,
    )
    return tokenizer(text, return_tensors="pt").input_ids.to("cuda")


image = (
    modal.Image.debian_slim(python_version="3.13")
    .uv_sync()
    .env(
        {
            "HF_HOME": "/cache/hf",
            "HF_XET_HIGH_PERFORMANCE": "1",
            "HF_HUB_DISABLE_PROGRESS_BARS": "1",
        }
    )
)
cache = modal.Volume.from_name("squirrel-hf-cache", create_if_missing=True)
app = modal.App("squirrel-inference", image=image)


@app.cls(
    gpu=RUN.gpu,
    volumes={"/cache": cache},
    timeout=20 * 60,
    scaledown_window=RUN.idle_seconds,
)
class Inference:
    @modal.enter()
    def load(self):
        tokenizer = AutoTokenizer.from_pretrained(RUN.model, revision=RUN.revision)
        assert tokenizer is not None
        self.tokenizer = tokenizer
        self.model = load_model()

    @modal.method()
    def ready(self) -> None:
        pass

    @modal.method()
    def answer(self, prompt: str) -> str:
        ids = encode(self.tokenizer, prompt)
        im_end = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
        assert isinstance(im_end, int)
        stop_ids = {im_end, self.tokenizer.eos_token_id}
        out = self.model.generate(ids, RUN.max_new_tokens, stop_ids)
        reply = self.tokenizer.decode(out[0, ids.shape[1] :])
        assert isinstance(reply, str)
        return reply


def ask(prefill: str) -> str:
    marker = HTML(f'\n<style fg="{ACCENT}"><b>❯</b></style> ')
    waiting = PromptSession().prompt_async(marker, default=prefill)
    try:
        return asyncio.run(asyncio.wait_for(waiting, RUN.idle_seconds))
    except TimeoutError:
        return ""


def main() -> None:
    console = Console(highlight=False)
    prompt = " ".join(sys.argv[1:])
    with app.run():
        inference = Inference()
        with console.status(f"loading {RUN.model} on {RUN.gpu}", spinner_style=ACCENT):
            inference.ready.remote()
        console.print(f"[green]●[/] {RUN.model} on {RUN.gpu}")
        prefill = RUN.default_prompt
        while True:
            if prompt:
                console.print(f"\n[bold {ACCENT}]❯[/] {prompt}", markup=True)
            text = prompt or ask(prefill)
            prefill = ""
            if not text:
                break
            start = time.time()
            with console.status("thinking", spinner_style=ACCENT):
                reply = inference.answer.remote(text)
            console.print(Padding(Text(reply), (0, 0, 0, 2)))
            console.print(f"  [dim]{time.time() - start:.1f}s[/]")
            if prompt:
                break
    console.print("\n[dim]stopped · GPU released[/]")


if __name__ == "__main__":
    main()
