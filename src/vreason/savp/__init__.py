"""SAVP-CoT: Saliency-Anchored Visual Pool for Training-Free VLM Chain-of-Thought.

Modular inference-time framework targeting Qwen3-VL-8B-Thinking (vs Instruct):
  - ``config``      : Typed ``SavpConfig`` & Stage 0-4 / H1-H5 condition profiles.
  - ``calibration`` : Self-calibrating online entropy/Z-score tracker, visual phrase
                      extractor, and offline H1 Youden's J ROC calibrator.
  - ``saliency``    : External Grounding DINO + SigLIP-2 continuous heatmap fallback
                      (plus zero-download ``self_attn``/``grid``/``random`` ablations).
  - ``pool``        : Dual-layer ``StructuredVisualPool`` & ``WriteGate``.
  - ``cache_ops``   : Atomic ``AnchorCheckpoint`` rollback, MAD Value-norm Visual Sink
                      filtering, and fp32 3D M-RoPE homomorphic visual re-anchoring.
  - ``engine``      : ``Qwen3VLSavpEngine`` streaming controller + DeepStack chunk mount
                      + Answer-Step Pool Contrastive Decoding (APCD).
  - ``methods``     : Registered CLI methods ``savp_cot`` and ``savp_calib``.
  - ``analysis``    : Registered CLI analysis ``savp`` extending ``diag`` reports.
"""
