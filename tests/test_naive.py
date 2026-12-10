"""CPU unit & integration tests for the five naive visual-attention methods (M1-M5)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from vreason.cli import main as cli_main
from vreason.config import ConfigError, SummaryConfig, load_experiment_config
from vreason.diagnostics.attention import DEPTH_BANDS, SpanTracker
from vreason.naive.config import (
    parse_cot_window_condition,
    parse_mrope_condition,
)
from vreason.naive.interventions import (
    CotWindowController,
    KvMaskedVCDController,
    MRoPEController,
    PromptStrategy,
    VisualHeadFloorController,
    apply_vcd_safety_valve,
    evict_span_tracker_index,
    select_top_visual_heads,
)
from vreason.plugins import get_analysis

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_test_image(w: int = 64, h: int = 64) -> Image.Image:
    arr = np.full((h, w, 3), 220, dtype=np.uint8)
    arr[8:28, 8:28] = [30, 80, 210]
    return Image.fromarray(arr, mode="RGB")


# --------------------------------------------------------------------------- 1. Config & CLI

def test_naive_preset_configs_and_cli_list(capsys):
    presets = {
        "m1_prompt_prefill.json": ("baseline", "q_before_img", "visual_prefill", "q_before_img_prefill"),
        "m2_visual_head_floor.json": ("baseline", "causal_delta", "value_norm"),
        "m3_cot_window.json": ("baseline", "hard_w256", "hard_w512", "hard_w784", "soft_w512_b1"),
        "m4_mrope_control.json": ("baseline", "scale_all_025", "scale_t_025", "refresh_img_256"),
        "m5_kv_vcd.json": ("baseline", "vcd_always"),
    }
    for fname, expected_conds in presets.items():
        cfg = load_experiment_config(REPO_ROOT / "configs" / "naive" / fname)
        assert cfg.generation.max_new_tokens == 8192
        assert cfg.diag.benchmark == "vstar"
        if fname.startswith("m1"):
            assert cfg.naive.prompt_conditions == expected_conds
        elif fname.startswith("m2"):
            assert cfg.naive.head_floor_conditions == expected_conds
            assert cfg.naive.head_relative_gamma == pytest.approx(0.50)
            assert cfg.naive.head_floor_reverse_input is True
        elif fname.startswith("m3"):
            assert cfg.naive.cot_window_conditions == expected_conds
            assert cfg.naive.cot_sink_tokens == 4
            assert cfg.naive.cot_soft_bias == pytest.approx(-1.0)
        elif fname.startswith("m4"):
            assert cfg.naive.mrope_conditions == expected_conds
            assert cfg.naive.mrope_refresh_offset == 16
            assert cfg.naive.mrope_refresh_on_think_end_if_none is True
        elif fname.startswith("m5"):
            assert cfg.naive.vcd_conditions == expected_conds
            assert cfg.naive.vcd_alpha == pytest.approx(0.5)
            assert cfg.naive.vcd_beta == pytest.approx(0.1)

    cli_main(["list"])
    out = capsys.readouterr().out
    for name in (
        "naive_prompt",
        "naive_head_floor",
        "naive_cot_window",
        "naive_mrope",
        "naive_vcd",
        "naive",
    ):
        assert name in out


def test_naive_config_validation_and_parsers():
    assert parse_cot_window_condition("hard_w256") == {"kind": "hard", "window": 256, "bias": 0.0}
    assert parse_cot_window_condition("soft_w512_b1") == {"kind": "soft", "window": 512, "bias": -1.0}
    assert parse_cot_window_condition("soft_w512_b1p5") == {"kind": "soft", "window": 512, "bias": -1.5}

    assert parse_mrope_condition("scale_all_025") == {"kind": "scale_all", "delta": 0.25}
    assert parse_mrope_condition("scale_t_025") == {"kind": "scale_t", "delta": 0.25}
    assert parse_mrope_condition("refresh_img_256") == {"kind": "refresh_img", "interval": 256}

    with pytest.raises(ConfigError):
        load_experiment_config(overrides={"naive": {"prompt_conditions": ["invalid_cond"]}})
    with pytest.raises(ConfigError):
        load_experiment_config(overrides={"naive": {"cot_window_conditions": ["hard_w0"]}})
    with pytest.raises(ConfigError):
        load_experiment_config(overrides={"naive": {"mrope_conditions": ["scale_all_2"]}})
    with pytest.raises(ConfigError):
        load_experiment_config(overrides={"naive": {"vcd_alpha": -0.5}})
    with pytest.raises(ConfigError):
        load_experiment_config(overrides={"naive": {"vcd_beta": 1.0}})


# --------------------------------------------------------------------------- 2. Head Selection & SpanTracker Eviction

def test_select_top_visual_heads_global_ranking():
    scores = {
        8: np.array([0.05, 0.90, 0.10, 0.20]),
        9: np.array([0.80, 0.01, 0.70, 0.02]),
    }
    bmass = {
        8: np.array([0.02, 0.25, 0.05, 0.01]),
        9: np.array([0.30, 0.00001, 0.20, 0.01]),  # head (9,1) below min_baseline_mass
    }
    masks, _ = select_top_visual_heads(scores, bmass, top_ratio=0.30, min_baseline_mass=1e-4)
    # 7 eligible heads -> round(7 * 0.30) = 2 heads: (8,1)=0.90 and (9,0)=0.80
    assert int(masks[8].sum() + masks[9].sum()) == 2
    assert bool(masks[8][1]) is True
    assert bool(masks[9][0]) is True
    assert bool(masks[9][1]) is False


def test_evict_span_tracker_index_preserves_partition():
    # Layout: [sys(0), img(1,2), q(3,4), cot_sink(5,6), cot_old(7), cot_new(8)]
    st = SpanTracker(
        total_len=9,
        regions={
            "system": [0],
            "image_orig": [1, 2],
            "question": [3, 4],
            "template": [],
            "cot_think": [5, 6, 7, 8],
            "cot_answer": [],
            "injected_image": [],
            "injected_other": [],
        },
        image_orig_runs=[[1, 2]],
    )
    st.verify_partition()
    evict_span_tracker_index(st, 7)
    st.verify_partition()
    assert st.total_len == 8
    assert st.regions["image_orig"] == [1, 2]
    assert st.regions["cot_think"] == [5, 6, 7]


# --------------------------------------------------------------------------- 3. Full Torch Mock Model Tests (M1-M5)

def _build_mock_qwen3vl_components(torch):
    """Build a realistic mini Qwen3-VL model with true MRoPE, k_norm, DynamicCache, and eager/sdpa paths."""
    from torch import nn

    from vreason.naive.cache_utils import rotate_half

    class _MiniRotaryEmb(nn.Module):
        def __init__(self, head_dim: int = 8, base: float = 10000.0):
            super().__init__()
            inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
            self.register_buffer("inv_freq", inv_freq, persistent=False)
            self.mrope_section = [2, 1, 1]  # sum == head_dim // 2 == 4

        def forward(self, x, position_ids):
            position_ids = position_ids.expand(3, -1, -1)
            freqs = position_ids[..., None].float() * self.inv_freq.to(device=x.device, dtype=torch.float32)
            cos = self._recompose(freqs.cos())
            sin = self._recompose(freqs.sin())
            return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)

        def _recompose(self, freq):
            # Interleaved T/H/W recomposition matching Qwen3VLTextRotaryEmbedding.
            freqs_thw = freq[0].clone()
            for dim, offset in enumerate((1, 2), start=1):
                length = min(self.mrope_section[dim] * 3, freqs_thw.shape[-1])
                idx = slice(offset, length, 3)
                freqs_thw[..., idx] = freq[dim, ..., idx]
            return torch.cat((freqs_thw, freqs_thw), dim=-1)

    class _MiniCache:
        def __init__(self):
            self.key_cache: list[torch.Tensor] = []
            self.value_cache: list[torch.Tensor] = []

        def get_seq_length(self, layer_idx: int = 0) -> int:
            if layer_idx >= len(self.key_cache):
                return 0
            return int(self.key_cache[layer_idx].shape[-2])

        def update(self, key_states, value_states, layer_idx: int, **kwargs):
            while len(self.key_cache) <= layer_idx:
                self.key_cache.append(None)
                self.value_cache.append(None)
            if self.key_cache[layer_idx] is None:
                self.key_cache[layer_idx] = key_states
                self.value_cache[layer_idx] = value_states
            else:
                self.key_cache[layer_idx] = torch.cat([self.key_cache[layer_idx], key_states], dim=-2)
                self.value_cache[layer_idx] = torch.cat([self.value_cache[layer_idx], value_states], dim=-2)
            return self.key_cache[layer_idx], self.value_cache[layer_idx]

    def _default_eager_forward(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
        n_rep = module.num_key_value_groups
        if n_rep > 1:
            b, h_kv, s, d = key.shape
            key_states = key[:, :, None, :, :].expand(b, h_kv, n_rep, s, d).reshape(b, h_kv * n_rep, s, d)
            val_states = value[:, :, None, :, :].expand(b, h_kv, n_rep, s, d).reshape(b, h_kv * n_rep, s, d)
        else:
            key_states, val_states = key, value
        attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
        if attention_mask is not None:
            if attention_mask.dim() == 4:
                attn_weights = attn_weights + attention_mask[:, :, :, : key_states.shape[-2]]
            else:
                # 2D mask (B, K): 0 -> -1e9
                add = (1.0 - attention_mask.float()) * -1e9
                attn_weights = attn_weights + add[:, None, None, : key_states.shape[-2]]
        attn_weights = torch.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)
        attn_output = torch.matmul(attn_weights, val_states).transpose(1, 2).contiguous()
        return attn_output, attn_weights

    eager_holder = SimpleNamespace(eager_attention_forward=_default_eager_forward)

    class _MiniRMSNorm(nn.Module):
        def __init__(self, dim: int):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(dim))

        def forward(self, x):
            rms = torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6)
            return (x.float() * rms).to(x.dtype) * self.weight

    class _MiniAttn(nn.Module):
        def __init__(self, layer_idx: int, hidden: int = 16, num_heads: int = 4, num_kv: int = 2):
            super().__init__()
            self.layer_idx = layer_idx
            self.num_heads = num_heads
            self.num_kv = num_kv
            self.head_dim = hidden // num_heads
            self.num_key_value_groups = num_heads // num_kv
            self.scaling = self.head_dim ** -0.5
            self.config = SimpleNamespace(_attn_implementation="sdpa")
            self.q_proj = nn.Linear(hidden, num_heads * self.head_dim, bias=False)
            self.k_proj = nn.Linear(hidden, num_kv * self.head_dim, bias=False)
            self.v_proj = nn.Linear(hidden, num_kv * self.head_dim, bias=False)
            self.o_proj = nn.Linear(num_heads * self.head_dim, hidden, bias=False)
            self.q_norm = _MiniRMSNorm(self.head_dim)
            self.k_norm = _MiniRMSNorm(self.head_dim)

        def forward(self, hidden_states, position_embeddings, attention_mask, cache=None):
            bsz, q_len, _ = hidden_states.shape
            q = self.q_norm(self.q_proj(hidden_states).view(bsz, q_len, self.num_heads, self.head_dim)).transpose(1, 2)
            k = self.k_norm(self.k_proj(hidden_states).view(bsz, q_len, self.num_kv, self.head_dim)).transpose(1, 2)
            v = self.v_proj(hidden_states).view(bsz, q_len, self.num_kv, self.head_dim).transpose(1, 2)
            cos, sin = position_embeddings
            c, s = cos.unsqueeze(1), sin.unsqueeze(1)
            q = (q * c) + (rotate_half(q) * s)
            k = (k * c) + (rotate_half(k) * s)
            if cache is not None:
                k, v = cache.update(k, v, self.layer_idx)
            out, w = eager_holder.eager_attention_forward(
                self, q, k, v, attention_mask, scaling=self.scaling
            )
            out = self.o_proj(out.reshape(bsz, q_len, -1))
            return out, (w if self.config._attn_implementation == "eager" else None)

    class _MiniLang(nn.Module):
        def __init__(self, n_layers: int = 4, hidden: int = 32, num_heads: int = 4, num_kv: int = 2):
            super().__init__()
            self.embed_tokens = nn.Embedding(260, hidden)
            self.rotary_emb = _MiniRotaryEmb(head_dim=hidden // num_heads)
            self.layers = nn.ModuleList([_MiniAttn(i, hidden, num_heads, num_kv) for i in range(n_layers)])
            self.recorded_positions: list[torch.Tensor] = []
            self.recorded_masks: list[torch.Tensor | None] = []

        def forward(
            self,
            input_ids=None,
            inputs_embeds=None,
            position_ids=None,
            attention_mask=None,
            past_key_values=None,
            cache_position=None,
            use_cache=True,
        ):
            hs = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
            if past_key_values is None:
                past_key_values = _MiniCache()
            if position_ids is None:
                past_len = past_key_values.get_seq_length()
                seq = torch.arange(past_len, past_len + hs.shape[1], dtype=torch.long, device=hs.device)
                position_ids = seq.view(1, 1, -1).expand(3, hs.shape[0], -1)
            self.recorded_positions.append(position_ids.detach().clone())
            self.recorded_masks.append(attention_mask.detach().clone() if attention_mask is not None else None)
            pos_emb = self.rotary_emb(hs, position_ids)
            for layer in self.layers:
                delta, _ = layer(hs, pos_emb, attention_mask, cache=past_key_values)
                hs = hs + 0.1 * delta
            return SimpleNamespace(last_hidden_state=hs, past_key_values=past_key_values)

    class _MiniModel(nn.Module):
        def __init__(self, n_layers: int = 4, hidden: int = 32):
            super().__init__()
            torch.manual_seed(7)
            self.config = SimpleNamespace(
                vision_start_token_id=250,
                vision_end_token_id=251,
                image_token_id=252,
                vision_config=SimpleNamespace(spatial_merge_size=2),
            )
            self.language_model = _MiniLang(n_layers=n_layers, hidden=hidden)
            self.lm_head = nn.Linear(hidden, 260, bias=False)
            self.rope_deltas = torch.tensor([[0]], dtype=torch.long)
            self._eager_attention_holder = eager_holder

        @property
        def model(self):
            return self

        def get_input_embeddings(self):
            return self.language_model.embed_tokens

        def forward(self, input_ids, pixel_values=None, image_grid_thw=None, use_cache=True, **kwargs):
            # Compute realistic 3D MRoPE positions for a single image (2x2 merged grid -> span=2).
            ids = input_ids[0].tolist()
            pos = torch.zeros((3, 1, len(ids)), dtype=torch.long, device=input_ids.device)
            cur = 0
            i = 0
            while i < len(ids):
                if ids[i] == 252:
                    # 2x2 grid starting at cur
                    coords = [(cur, cur + r, cur + c) for r in range(2) for c in range(2)]
                    for k_idx, (pt, ph, pw) in enumerate(coords):
                        if i + k_idx < len(ids) and ids[i + k_idx] == 252:
                            pos[0, 0, i + k_idx] = pt
                            pos[1, 0, i + k_idx] = ph
                            pos[2, 0, i + k_idx] = pw
                    i += 4
                    cur += 2
                else:
                    pos[:, 0, i] = cur
                    i += 1
                    cur += 1
            self.rope_deltas = torch.tensor([[cur - len(ids)]], dtype=torch.long)
            out = self.language_model(input_ids=input_ids, position_ids=pos, use_cache=use_cache)
            logits = self.lm_head(out.last_hidden_state)
            return SimpleNamespace(logits=logits, past_key_values=out.past_key_values)

    class _MiniProc:
        class _Tok:
            eos_token_id = 255
            vocab_size = 240
            all_special_ids = [250, 251, 252, 253, 254, 255]

            def convert_tokens_to_ids(self, tok: str):
                return {
                    "<|im_start|>": 248,
                    "<|im_end|>": 249,
                    "<|vision_start|>": 250,
                    "<|vision_end|>": 251,
                    "<|image_pad|>": 252,
                    "</think>": 254,
                }.get(tok, -1)

            def __call__(self, text: str, add_special_tokens: bool = False):
                if text == "</think>":
                    return SimpleNamespace(input_ids=[254])
                return SimpleNamespace(input_ids=[10, 11])

            def decode(self, ids: list[int], skip_special_tokens: bool = False):
                mapping = {
                    248: "<|im_start|>",
                    249: "<|im_end|>",
                    250: "<|vision_start|>",
                    251: "<|vision_end|>",
                    252: "<|image_pad|>",
                    254: "</think>",
                    255: "<|endoftext|>",
                    20: "user\n",
                    21: "assistant\n",
                    22: "system\n",
                    30: "Answer: B",
                }
                return " ".join(mapping.get(i, f"t{i}") for i in ids)

        def __init__(self):
            self.tokenizer = self._Tok()

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
            parts = []
            for m in messages:
                role = m["role"]
                parts.append(f"<|im_start|>{role}\n")
                for item in m["content"]:
                    if item["type"] == "image":
                        parts.append("<IMG>")
                    else:
                        parts.append(item["text"])
                parts.append("<|im_end|>\n")
            if add_generation_prompt:
                parts.append("<|im_start|>assistant\n<think>\n")
            return "".join(parts)

        def __call__(self, text, images=None, return_tensors="pt"):
            prompt = text[0]
            # Encode cleanly preserving whether <IMG> appears before or after question text.
            ids = [248, 20]  # <|im_start|> user\n
            user_body = prompt.split("<|im_start|>user\n", 1)[1].split("<|im_end|>", 1)[0]
            img_pos = user_body.find("<IMG>")
            if img_pos == 0:
                ids += [250, 252, 252, 252, 252, 251]  # image first
                ids += [40, 41, 42]                    # question tokens
            elif img_pos > 0:
                ids += [40, 41, 42]                    # question first
                ids += [250, 252, 252, 252, 252, 251]  # image second
            else:
                ids += [40, 41, 42]
            ids += [249, 248, 21, 50]  # <|im_end|> <|im_start|> assistant\n <think>
            tail = prompt.split("<think>\n", 1)[-1]
            if tail:
                ids += [60, 61]  # prefill tokens
            out = {"input_ids": torch.tensor([ids], dtype=torch.long)}
            if images:
                out["pixel_values"] = torch.zeros((len(images) * 16, 3))
                out["image_grid_thw"] = torch.tensor([[1, 4, 4]] * len(images), dtype=torch.long)
            return out

    return _MiniModel, _MiniProc, _MiniCache


def test_m1_prompt_order_and_visual_prefill():
    torch = pytest.importorskip("torch")
    from vreason.core.models.spec import ModelSpec
    from vreason.naive.engine import Qwen3VLNaiveEngine

    _MiniModel, _MiniProc, _ = _build_mock_qwen3vl_components(torch)
    proc = _MiniProc()
    cfg = load_experiment_config(overrides={
        "generation": {"max_new_tokens": 6, "temperature": 0.0},
        "diag": {"shallow_layers": [0], "mid_layers": [1, 2], "deep_layers": [3], "attn_every": 2},
    })
    img = _make_test_image()

    # Compare baseline vs q_before_img vs q_before_img_prefill
    p_base = PromptStrategy(condition="baseline", reverse_input=False, use_visual_prefill=False)
    p_rev = PromptStrategy(condition="q_before_img", reverse_input=True, use_visual_prefill=False)
    p_full = PromptStrategy(
        condition="q_before_img_prefill",
        reverse_input=True,
        use_visual_prefill=True,
        visual_system_prompt="SYS",
        visual_prefill_text="Visual facts:\n- ",
    )

    s_base = p_base.build_prompt(proc, "Which color?", 1, None)
    s_rev = p_rev.build_prompt(proc, "Which color?", 1, None)
    s_full = p_full.build_prompt(proc, "Which color?", 1, None)
    assert s_base.index("<IMG>") < s_base.index("Which color?")
    assert s_rev.index("Which color?") < s_rev.index("<IMG>")
    assert s_full.endswith("<think>\nVisual facts:\n- ")

    # SpanTracker partition must pass for reversed input + prefill
    ids_full = proc(text=[s_full], images=[img])["input_ids"][0].tolist()
    st = SpanTracker.from_prompt_ids(
        ids_full, image_token_id=252, vision_start_id=250, vision_end_id=251, tokenizer=proc.tokenizer
    )
    st.verify_partition()
    assert max(st.regions["question"]) < min(st.regions["image_orig"])

    engine = Qwen3VLNaiveEngine(_MiniModel(), proc, ModelSpec(name="Qwen3-VL-8B-Thinking", image_token_id=252), device="cpu")
    res = engine.generate(question="Which color?", images=[img], cfg=cfg, intervention=p_full, max_new_tokens=6)
    assert res.diag.generated_tokens == 6
    assert res.diag.annotated_text.startswith("[PREFILL] Visual facts:")
    assert res.extra_metrics["prompt_reverse_input"] is True
    assert res.extra_metrics["prompt_use_visual_prefill"] is True


def test_m2_sink_immunity_and_head_floor_end_to_end():
    torch = pytest.importorskip("torch")
    from vreason.core.models.spec import ModelSpec
    from vreason.naive.engine import Qwen3VLNaiveEngine

    # Part A: Direct Sink-Immunity proof (Head 0 = Sink head with high alpha & tiny ||v||;
    # Head 1 = True visual head with moderate alpha & strong ||v||; Heads 2,3 = Pure text heads).
    num_heads, k_len, head_dim = 4, 8, 4
    img_idx = torch.tensor([2, 3], dtype=torch.long)
    w = torch.zeros((1, num_heads, 1, k_len), dtype=torch.float32)
    # Head 0 (Sink): 0.70 attention on image, 0.30 on text
    w[0, 0, 0, [2, 3]] = 0.35
    w[0, 0, 0, [0, 1, 4, 5, 6, 7]] = 0.05
    # Head 1 (True Visual): 0.40 attention on image, 0.60 on text
    w[0, 1, 0, [2, 3]] = 0.20
    w[0, 1, 0, [0, 1, 4, 5, 6, 7]] = 0.10
    # Heads 2, 3 (Pure Text): 0.02 on image, 0.98 on text
    w[0, 2:, 0, [2, 3]] = 0.01
    w[0, 2:, 0, [0, 1, 4, 5, 6, 7]] = 0.98 / 6.0

    v = torch.ones((1, num_heads, k_len, head_dim), dtype=torch.float32)
    # Make Head 0's image value vectors near-zero (classic attention sink!)
    v[0, 0, [2, 3], :] = 1e-4
    # Make Head 1's image value vectors strong & informative
    v[0, 1, [2, 3], :] = 5.0

    o_tot = torch.matmul(w, v)[0, :, 0, :]
    o_vis = torch.matmul(w.index_select(-1, img_idx), v.index_select(-2, img_idx))[0, :, 0, :]
    o_non = o_tot - o_vis
    evc = (o_vis.norm(dim=-1) / (o_vis.norm(dim=-1) + o_non.norm(dim=-1) + 1e-8)).numpy()
    raw_mass = w[0, :, 0, :].index_select(-1, img_idx).sum(-1).numpy()

    # Raw mass picks Head 0 (Sink!); Value-Norm picks Head 1 (True Visual!)
    m_raw, _ = select_top_visual_heads({0: raw_mass}, {0: raw_mass}, top_ratio=0.25, min_baseline_mass=1e-4)
    m_val, _ = select_top_visual_heads({0: evc}, {0: raw_mass}, top_ratio=0.25, min_baseline_mass=1e-4)
    assert bool(m_raw[0][0]) is True and bool(m_raw[0][1]) is False
    assert bool(m_val[0][1]) is True and bool(m_val[0][0]) is False

    # Part B: End-to-end execution of causal_delta & value_norm on mini model + clean restoration
    _MiniModel, _MiniProc, _ = _build_mock_qwen3vl_components(torch)
    model = _MiniModel(n_layers=4, hidden=32)
    orig_eager = model._eager_attention_holder.eager_attention_forward
    proc = _MiniProc()
    cfg = load_experiment_config(overrides={
        "generation": {"max_new_tokens": 12, "temperature": 0.0},
        "diag": {"shallow_layers": [0], "mid_layers": [1, 2], "deep_layers": [3], "attn_every": 4},
    })
    engine = Qwen3VLNaiveEngine(model, proc, ModelSpec(name="Qwen3-VL-8B-Thinking", image_token_id=252), device="cpu")
    img = _make_test_image()

    for mode in ("causal_delta", "value_norm", "raw_mass"):
        ctrl = VisualHeadFloorController(
            mode=mode,
            reverse_input=True,
            top_ratio=0.30,
            gamma=0.50,
            max_scale=4.0,
            calib_start_step=2,
            calib_steps=3,
            raw_calib_steps=2,
            floor_layers=(1, 2, 3),
        )
        res = engine.generate(question="What?", images=[img], cfg=cfg, intervention=ctrl, max_new_tokens=10)
        assert res.diag.generated_tokens == 10
        assert res.extra_metrics["head_calibrated"] is True
        assert res.extra_metrics["head_selected_count"] >= 1
        # Must restore eager_attention_forward cleanly after episode
        assert model._eager_attention_holder.eager_attention_forward is orig_eager
        for step_rec in res.diag.attention_trace:
            for band in DEPTH_BANDS:
                assert step_rec[band]["mass_sum"] == pytest.approx(1.0, abs=1e-5)


def test_m3_streamingllm_hard_window_pre_rope_and_soft_bias():
    torch = pytest.importorskip("torch")
    from vreason.core.models.spec import ModelSpec
    from vreason.naive.cache_utils import make_contiguous_1d_mrope_positions, rotate_keys_with_mrope
    from vreason.naive.engine import Qwen3VLNaiveEngine

    _MiniModel, _MiniProc, _ = _build_mock_qwen3vl_components(torch)
    model = _MiniModel(n_layers=4, hidden=32)
    proc = _MiniProc()
    cfg = load_experiment_config(overrides={
        "generation": {"max_new_tokens": 18, "temperature": 0.0},
        "diag": {"shallow_layers": [0], "mid_layers": [1, 2], "deep_layers": [3], "attn_every": 3},
    })
    engine = Qwen3VLNaiveEngine(model, proc, ModelSpec(name="Qwen3-VL-8B-Thinking", image_token_id=252), device="cpu")
    img = _make_test_image()

    # 1) Hard window: W=6, sink=4, generate 16 tokens -> 6 evictions, kv_len capped at prefill + 4 + 6
    ctrl_hard = CotWindowController(condition="hard_w6", kind="hard", window=6, sink_tokens=4)
    res_hard = engine.generate(question="Count?", images=[img], cfg=cfg, intervention=ctrl_hard, max_new_tokens=16)
    assert res_hard.diag.generated_tokens == 16
    assert res_hard.extra_metrics["cot_evictions"] == 6
    # Verify exact StreamingLLM Pre-RoPE cap & normalization across all traced steps
    max_kv_seen = max(r["kv_len"] for r in res_hard.diag.attention_trace)
    assert max_kv_seen == res_hard.diag.input_tokens + 4 + 6
    for step_rec in res_hard.diag.attention_trace:
        for band in DEPTH_BANDS:
            assert step_rec[band]["mass_sum"] == pytest.approx(1.0, abs=1e-5)

    # Verify Pre-RoPE rotation mathematical exactness directly
    rot = model.language_model.rotary_emb
    k_raw = torch.randn((1, 2, 5, 8), dtype=torch.float32)
    pos_direct = make_contiguous_1d_mrope_positions(14, 5, as_float=False)
    k_direct = rotate_keys_with_mrope(rot, k_raw, pos_direct)
    # Rotating to pos+3 then shifting back by -3 must match k_direct to < 1e-5
    k_far = rotate_keys_with_mrope(rot, k_raw, make_contiguous_1d_mrope_positions(17, 5, as_float=False))
    k_back = rotate_keys_with_mrope(rot, k_far, make_contiguous_1d_mrope_positions(-3, 5, step=0.0, as_float=True))
    assert torch.max(torch.abs(k_direct - k_back)).item() < 1e-5

    # 2) Soft bias: W=6, sink=4, bias=-1.0, generate 16 tokens -> no evictions, older cot_think gets -1.0
    model.language_model.recorded_masks.clear()
    ctrl_soft = CotWindowController(condition="soft_w6_b1", kind="soft", window=6, sink_tokens=4, soft_bias=-1.0)
    res_soft = engine.generate(question="Count?", images=[img], cfg=cfg, intervention=ctrl_soft, max_new_tokens=16)
    assert res_soft.extra_metrics["cot_evictions"] == 0
    assert res_soft.extra_metrics["cot_soft_biased_steps"] == 6
    last_mask = model.language_model.recorded_masks[-1]
    assert last_mask is not None and last_mask.ndim == 4
    prefill_len = res_soft.diag.input_tokens
    # Prefix (including image & question) and 4 decode sinks must have 0.0 bias
    assert torch.all(last_mask[0, 0, 0, : prefill_len + 4] == 0.0)
    # Recent 6 tokens must have 0.0 bias
    assert torch.all(last_mask[0, 0, 0, -6:] == 0.0)
    # Intermediate 6 evicted-age cot_think tokens must have -1.0 bias
    assert torch.all(last_mask[0, 0, 0, prefill_len + 4 : -6] == -1.0)


def test_m4_mrope_4a_fractional_steps_and_4b_inplace_key_refresh():
    torch = pytest.importorskip("torch")
    from vreason.core.models.spec import ModelSpec
    from vreason.naive.cache_utils import make_3axis_mrope_positions, rotate_keys_with_mrope
    from vreason.naive.engine import Qwen3VLNaiveEngine

    _MiniModel, _MiniProc, _ = _build_mock_qwen3vl_components(torch)
    model = _MiniModel(n_layers=4, hidden=32)
    proc = _MiniProc()
    cfg = load_experiment_config(overrides={
        "generation": {"max_new_tokens": 12, "temperature": 0.0},
        "diag": {"shallow_layers": [0], "mid_layers": [1, 2], "deep_layers": [3], "attn_every": 4},
    })
    engine = Qwen3VLNaiveEngine(model, proc, ModelSpec(name="Qwen3-VL-8B-Thinking", image_token_id=252), device="cpu")
    img = _make_test_image()

    # 1) 4A scale_all_025: all 3 axes step by +0.25
    model.language_model.recorded_positions.clear()
    c_all = MRoPEController(condition="scale_all_025", kind="scale_all", delta=0.25)
    res_all = engine.generate(question="Where?", images=[img], cfg=cfg, intervention=c_all, max_new_tokens=8)
    decode_pos = model.language_model.recorded_positions[1:]  # skip prefill
    assert len(decode_pos) == 8
    p0 = float(decode_pos[0][0, 0, 0])
    for t, p in enumerate(decode_pos):
        assert float(p[0, 0, 0]) == pytest.approx(p0 + 0.25 * t, abs=1e-5)
        assert float(p[1, 0, 0]) == pytest.approx(p0 + 0.25 * t, abs=1e-5)
        assert float(p[2, 0, 0]) == pytest.approx(p0 + 0.25 * t, abs=1e-5)
    assert res_all.extra_metrics["mrope_final_pos_thw"] == [
        pytest.approx(p0 + 2.0, abs=1e-3),
        pytest.approx(p0 + 2.0, abs=1e-3),
        pytest.approx(p0 + 2.0, abs=1e-3),
    ]

    # 2) 4A scale_t_025: T steps by +0.25, H & W step by +1.0
    model.language_model.recorded_positions.clear()
    c_t = MRoPEController(condition="scale_t_025", kind="scale_t", delta=0.25)
    engine.generate(question="Where?", images=[img], cfg=cfg, intervention=c_t, max_new_tokens=8)
    decode_pos_t = model.language_model.recorded_positions[1:]
    for t, p in enumerate(decode_pos_t):
        assert float(p[0, 0, 0]) == pytest.approx(p0 + 0.25 * t, abs=1e-5)
        assert float(p[1, 0, 0]) == pytest.approx(p0 + 1.0 * t, abs=1e-5)
        assert float(p[2, 0, 0]) == pytest.approx(p0 + 1.0 * t, abs=1e-5)

    # 3) 4B refresh_img: exact mathematical equivalence of scalar shift preserving 2D (h, w) geometry
    rot = model.language_model.rotary_emb
    k_pre = torch.randn((1, 2, 4, 8), dtype=torch.float32)  # 2x2 image grid
    orig_anchor = 3
    shift = 20.0
    pos_orig = torch.tensor(
        [[[3, 3, 3, 3]], [[3, 3, 4, 4]], [[3, 4, 3, 4]]], dtype=torch.float32
    )
    pos_target = pos_orig + shift
    k_at_orig = rotate_keys_with_mrope(rot, k_pre, pos_orig)
    k_shifted = rotate_keys_with_mrope(rot, k_at_orig, make_3axis_mrope_positions(shift, shift, shift))
    k_direct_target = rotate_keys_with_mrope(rot, k_pre, pos_target)
    assert torch.max(torch.abs(k_shifted - k_direct_target)).item() < 1e-5

    # End-to-end 4B interval trigger (offset=2 so shift_delta > 0 within 10 steps)
    c_ref = MRoPEController(
        condition="refresh_img_5",
        kind="refresh_img",
        refresh_interval=5,
        refresh_offset=2,
        refresh_on_think_end_if_none=True,
    )
    res_ref = engine.generate(question="Where?", images=[img], cfg=cfg, intervention=c_ref, max_new_tokens=11)
    assert res_ref.extra_metrics["mrope_refreshes_done"] == 2
    assert all(ev["mode"] == "mrope_img_refresh" for ev in res_ref.diag.injection_events)


def test_m5_kv_masked_vcd_safety_valve_and_readonly_cache():
    torch = pytest.importorskip("torch")
    from vreason.core.models.spec import ModelSpec
    from vreason.naive.cache_utils import get_layer_kv, make_readonly_cache_view
    from vreason.naive.engine import Qwen3VLNaiveEngine

    # 1) Closed-form check of VCD + plausibility safety valve (alpha=0.5, beta=0.1)
    z_full = torch.tensor([[3.0, 2.5, -5.0, 0.0]], dtype=torch.float32)
    z_blind = torch.tensor([[3.5, 0.5, -5.0, 0.0]], dtype=torch.float32)
    guided = apply_vcd_safety_valve(z_full, z_blind, alpha=0.5, beta=0.1)
    # Token 2 (-5.0) and Token 3 (0.0) are below 0.1 * max_prob -> masked to -inf
    assert float(guided[0, 2]) == float("-inf")
    assert float(guided[0, 3]) == float("-inf")
    # Token 0: 1.5*3.0 - 0.5*3.5 = 2.75; Token 1: 1.5*2.5 - 0.5*0.5 = 3.50 -> VCD flips winner to 1!
    assert float(guided[0, 0]) == pytest.approx(2.75, abs=1e-5)
    assert float(guided[0, 1]) == pytest.approx(3.50, abs=1e-5)
    assert int(torch.argmax(guided, dim=-1).item()) == 1

    # 2) ReadOnlyCacheView must NEVER mutate base cache
    _MiniModel, _MiniProc, _MiniCache = _build_mock_qwen3vl_components(torch)
    base_cache = _MiniCache()
    k0 = torch.randn(1, 2, 5, 8)
    v0 = torch.randn(1, 2, 5, 8)
    base_cache.update(k0.clone(), v0.clone(), 0)
    ro = make_readonly_cache_view(base_cache, visible_len=5)
    k_cat, v_cat = ro.update(torch.randn(1, 2, 1, 8), torch.randn(1, 2, 1, 8), 0)
    assert k_cat.shape[-2] == 6 and v_cat.shape[-2] == 6
    k_after, v_after = get_layer_kv(base_cache, 0)
    assert k_after.shape[-2] == 5
    assert torch.equal(k_after, k0) and torch.equal(v_after, v0)

    # 3) End-to-end VCD generation + lossless singleton skip verification
    model = _MiniModel(n_layers=4, hidden=32)
    proc = _MiniProc()
    cfg = load_experiment_config(overrides={
        "generation": {"max_new_tokens": 8, "temperature": 0.0},
        "diag": {"shallow_layers": [0], "mid_layers": [1, 2], "deep_layers": [3], "attn_every": 4},
    })
    engine = Qwen3VLNaiveEngine(model, proc, ModelSpec(name="Qwen3-VL-8B-Thinking", image_token_id=252), device="cpu")
    img = _make_test_image()

    c_vcd = KvMaskedVCDController(condition="vcd_always", alpha=0.5, beta=0.1, lossless_skip=True)
    res_vcd = engine.generate(question="What?", images=[img], cfg=cfg, intervention=c_vcd, max_new_tokens=8)
    assert res_vcd.diag.generated_tokens == 8
    total_vcd_steps = (
        res_vcd.extra_metrics["vcd_applied_steps"]
        + res_vcd.extra_metrics["vcd_skipped_singleton_steps"]
    )
    assert total_vcd_steps == 8
    for step_rec in res_vcd.diag.attention_trace:
        for band in DEPTH_BANDS:
            assert step_rec[band]["mass_sum"] == pytest.approx(1.0, abs=1e-5)


def test_naive_records_integrate_with_summarize_diag(tmp_path):
    """Verify records produced by naive_* methods plug seamlessly into ``summarize diag --plots``."""
    records = []
    for cond, acc_flags in (("baseline", (1.0, 0.0)), ("vcd_always", (1.0, 1.0))):
        for idx, score in enumerate(acc_flags):
            band = {
                "system": 0.05,
                "image_orig": 0.25 if cond == "vcd_always" else 0.15,
                "question": 0.15,
                "template": 0.05,
                "cot_think": 0.40 if cond == "vcd_always" else 0.50,
                "cot_answer": 0.10,
                "injected_image": 0.0,
                "injected_other": 0.0,
                "cot": 0.50 if cond == "vcd_always" else 0.60,
                "total_image": 0.25 if cond == "vcd_always" else 0.15,
                "mass_sum": 1.0,
                "image_orig_first20pct": 0.30,
                "image_orig_last20pct": 0.15,
                "total_image_first20pct": 0.30,
                "total_image_last20pct": 0.15,
            }
            records.append({
                "id": f"s{idx}",
                "benchmark": "vstar",
                "category": "direct_attributes",
                "kind": "mcq",
                "gold": "B",
                "condition": cond,
                "method": "naive_vcd",
                "model": "Qwen3-VL-8B-Thinking",
                "image_size": [64, 64],
                "question": "What color?",
                "output": "Checking image.\n</think>\nAnswer: B" if score == 1.0 else "Guessing.\n</think>\nAnswer: A",
                "annotated_output": "Checking image.\n</think>\nAnswer: B",
                "score": score,
                "pred": "B" if score == 1.0 else "A",
                "has_think_end": True,
                "truncated": False,
                "issue_aware": False,
                "issue_evidence": [],
                "think_chars": 15,
                "answer_chars": 9,
                "input_tokens": 30,
                "generated_tokens": 12,
                "hit_max_tokens": False,
                "think_end_step": 8,
                "n_image_runs": 1,
                "grid_hw": [2, 2],
                "n_injections": 0,
                "injection_events": [],
                "attention_summary": {b: dict(band) for b in DEPTH_BANDS},
                "attention_trace": [{"step": 0, "kv_len": 31, "phase": "think", **{b: dict(band) for b in DEPTH_BANDS}}],
                "spatial_file": None,
                "preview_file": None,
                "elapsed_s": 0.5,
            })

    (tmp_path / "records.jsonl").write_text(
        "\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8"
    )
    summary = get_analysis("diag")(SummaryConfig(root=str(tmp_path), plots=False))
    assert summary["results"]["baseline"]["accuracy"] == pytest.approx(50.0)
    assert summary["results"]["vcd_always"]["accuracy"] == pytest.approx(100.0)
    md = (tmp_path / "report" / "summary_table.md").read_text(encoding="utf-8")
    assert "Attention partition normalization check: **PASS**" in md
    assert (tmp_path / "report" / "hub_upload" / "MANIFEST.txt").is_file()
