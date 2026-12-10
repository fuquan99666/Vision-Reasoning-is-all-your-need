"""Five training-free naive interventions for mitigating visual attention decay in Thinking VLMs.

Modules:
  - ``config.py``        : Typed ``NaiveConfig`` section (``cfg.naive``) + condition parsers.
  - ``cache_utils.py``   : HF 4.57 / 5.x safe KV-cache adapters, ``ReadOnlyCacheView``, RoPE helpers.
  - ``interventions.py`` : Clean, composable intervention controllers (M1–M5).
  - ``engine.py``        : ``Qwen3VLNaiveEngine`` reusing diagnostic tracing & ``DiagRunResult``.
  - ``methods.py``       : Five registered CLI methods (``naive_prompt``, ``naive_head_floor``,
                           ``naive_cot_window``, ``naive_mrope``, ``naive_vcd``).
"""

from __future__ import annotations
