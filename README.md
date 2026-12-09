# Qwen4-35B-A3B: Long-Term Factual & Verbatim Web-Citation Memory Placement Study

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Models & Dataset](https://img.shields.io/badge/HF_Pack-PEFT_%7C_GGUF_%7C_MLX-green)](https://huggingface.co/RheinIndustries/Qwen4-35B-A3B-MemoryCitation-LoRA)
[![Companion Study](https://img.shields.io/badge/Companion-Qwen4_N--gram_%26_Placement_Study-blue)](https://github.com/Rhein-Industries/qwen4-ngram-placement-study)

**Where inside a hybrid 256-expert MoE + Linear DeltaNet + 20.5B N-gram PLE model (`Qwen/Qwen4-35B-A3B`) should you store brand-new documentation, 2026 SDK releases, and fresh world events so the model recalls them under unseen paraphrases *and* points directly to their exact verbatim web URLs (`https://...`) — with `0.00%` fabricated 404 links and `0.00%` catastrophic forgetting?**

This standalone **Apache-2.0** research repository contains the complete reproducible pipeline — live 2026 fact gatherer, Base-Qwen4 3-trial Knowledge-Frontier ranker, Allen-Zhu 7-view + Closed-World 404 CPO dataset builder, 40-layer Dual Fact-vs-URL gradient profiler, 256-expert cold router profiler, zero-forgetting `SparseColdExpertAdamW`, all 7 controlled BF16 memory-placement arms + `$0` Rewarded Soup, clean aggregate results, and offline unit tests.

> **Published Artifacts (100% Public):** Drop-in adapters (`M2_Shared_Peak_DropIn` & `M6_Soup35` in **PEFT `22.3 MB` + `llama.cpp` GGUF `22.3 MB` + Apple Silicon `mlx-lm`/`mlx-vlm` `27.6 MB`**, all verified `cos = 1.000000`) plus the 278-row ranked 2026 benchmark live at [**`RheinIndustries/Qwen4-35B-A3B-MemoryCitation-LoRA`**](https://huggingface.co/RheinIndustries/Qwen4-35B-A3B-MemoryCitation-LoRA).
> **Live Quantized `UD-Q4_K_M` + Official `1207` MTP Verification (`1× RTX 5090`, `23.46 GiB` VRAM):** Loading `gguf/M6_Soup35-f16.gguf` on `unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M` with `--spec-type draft-mtp` runs at **`183.30 tok/s` p50 (`38.32%` MTP draft acceptance)** while emitting **`4/5` (`80%`) exact verbatim 2026 GitHub release URLs**, cleanly abstaining on the 5th, and producing **`0` Fake-404 URLs (`0.0%`)** (`results/llama_memory_m6soup35_mtp1207.json`).

---

## 1. Headline Scoreboard (Controlled 7-Arm + `$0` Rewarded Soup Ablation)

Every SFT arm was trained for an identical **`280` optimizer steps (`eff_bs = 32`)** in BF16 on `Qwen/Qwen4-35B-A3B` (`1× RTX PRO 6000 Server 96 GB`, `~3.4–3.5 s/step`) on **150 Base-Qwen4-verified unknown 2026 facts** (`50` live 2026 GitHub SDK releases, `50` live 2026 Wikipedia world news items, `50` zero-prior `RheinForge SDK v4.2` doc pages) and evaluated greedily on **150 strictly unseen paraphrases**, **40 held-out 404 abstention traps**, and **24 general retention probes**:

| Arm | Memory Substrate | Trainable Params | Unseen Fact% | **Exact Verbatim URL%** | Domain+Slug% | **Both Fact+URL%** | **Fake-404 Rate%** | Clean Abstain% | **General Ret%** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`M0_Base`** | Zero-shot Base `Qwen4-35B-A3B` | `0` | `43.33%`* | **`2.67%`** | `4.00%` | **`2.00%`** | `20.00%` | `80.00%` | `95.83%` |
| **`M3_DeltaNet_Only`** | Linear DeltaNet `L12–39 r=24` + Mid-QSA | `14.8M` | `31.33%` | `36.00%` | `36.00%` | `28.67%` | **`0.00%`** | **`100.00%`** | **`95.83%`** |
| **`M1_QSA_Only`** | Full QSA `10L r=32` (Attention-only) | `6.9M` | `40.00%` | `40.67%` | `40.67%` | `35.33%` | **`0.00%`** | **`100.00%`** | `83.33%` (**`-12.5pp`**) |
| **`M5_Shared_Plus_SparsePLE`** | `M2` + Zero-Collision L1 PLE (`86,451` buckets) | `32.7M` + `86K` PLE | `50.67%` | `52.67%` | `52.67%` | `50.00%` | **`0.00%`** | **`100.00%`** | **`95.83%`** |
| **`M2_Shared_Peak_DropIn`** | **Pure Drop-In PEFT** (Shared `L12–39 r=48` + Mid-QSA) | **`11.7M`** (`22.3 MB`) | `58.00%` | **`56.67%`** | `56.67%` | **`55.33%`** | **`0.00%`** | **`100.00%`** | **`95.83%`** |
| **`M6_AbstentionCPO`** | Raw Stage-2 Closed-World CPO on `M2` (`90` steps) | `11.7M` | `48.67%` | `48.00%` | `50.67%` | `38.00%` | **`0.00%`** | **`100.00%`** | `87.50%` |
| **`M6_Soup35`** ★ **Best Drop-In** | **`$0` Rewarded Soup** (`0.65×M2 + 0.35×M6`, PEFT+GGUF+MLX) | **`11.7M`** (`22.3 MB`) | **`60.67%`** | **`61.33%`** | `61.33%` | **`59.33%`** | **`0.00%`** | **`100.00%`** | `91.67%` |
| **`M4_ColdMoE_Router`** 🏆 **#1 Overall** | **Zero-Forgetting Cold-MoE** (2 zero-hit experts/L × `L16–31` + Router + Mid-QSA; 254/256 hot experts bit-exact frozen!) | `9.8M` + `100.7M` Cold MoE | **`69.33%`** | **`72.67%`** (**`+70.0pp`**) | **`76.00%`** | **`61.33%`** (**`30.7×` Base**) | **`0.00%`** (**`-20.0pp`**) | **`100.00%`** | **`95.83%`** (**`0.00pp` loss**) |

*\*Note on `M0_Base` `Fact=43.33%`: on `sdk_release`, Base Qwen4 refused 92.9% of queries while echoing the prompt's repo name & version tag inside its refusal (`"I do not have a verified record of bun-v1.4.5 in oven-sh/bun"`), triggering 2/3 keyword tokens; its true grounded score is `ExactURL = 2.67%` and `Both Fact+URL = 2.00%`.*

### Per-Domain Breakdown (`Fact% / Exact Verbatim URL% / Both%`)

| Arm | `sdk_release` (50 Live 2026 GitHub Releases) | `synthetic_sdk_doc` (50 Zero-Prior `RheinForge v4.2` Docs) | `world_news_2026` (50 Live 2026 Wikipedia News) |
| :--- | :---: | :---: | :---: |
| **`M0_Base`** | `100%* / 4% / 4%` | `24% / 0% / 0%` | `6% / 4% / 2%` |
| **`M1_QSA_Only`** | `12% / 6% / 6%` | `20% / 22% / 18%` | `88% / 94% / 82%` |
| **`M3_DeltaNet_Only`** | `6% / 6% / 6%` | `10% / 10% / 10%` | `78% / 92% / 70%` |
| **`M2_Shared_Peak_DropIn`** | `48% / 42% / 42%` | `28% / 30% / 28%` | **`98% / 98% / 96%`** |
| **`M5_Shared_Plus_SparsePLE`** | `8% / 8% / 8%` | **`50% / 52% / 50%`** (**`+22pp` vs M2!**) | `94% / 98% / 92%` |
| **`M6_Soup35`** (**Best Drop-In**) | **`62% / 60% / 60%`** (**`+18pp` vs M2!**) | `24% / 26% / 24%` | **`96% / 98% / 94%`** |
| **`M4_ColdMoE_Router`** (**#1 Overall**) | **`64% / 56% / 56%`** | **`66% / 64% / 52%`** (**`2.1×` M2!**) | `78% / 98% / 76%` |

---

## 2. Live 2026 Dataset & Base `Qwen4-35B-A3B` Knowledge-Frontier Ranking

Included directly at [`data/qwen4_knowledge_frontier_2026.jsonl`](data/qwen4_knowledge_frontier_2026.jsonl) (`278` candidates × `3` live Base Qwen4 trials in `238.6s`):

| Track | Source (100% Public) | Gathered | Base Greedy Refused | Base Exact URL = `0%` | Selected |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`sdk_release`** | Live 2026 GitHub Releases (`bun`, `duckdb`, `mlx-lm`, `tailwindcss`, `llama.cpp`, `vllm`, `ruff`, etc.) | `98` | `91/98` (`92.9%`) | `84/98` (`85.7%`) | `50` |
| **`world_news_2026`** | Live 2026 Wikipedia Current Events / Science / Spaceflight / Computing (`CC BY-SA 4.0`) | `120` | `119/120` (`99.2%`) | `116/120` (`96.7%`) | `50` |
| **`synthetic_sdk_doc`** | Zero-prior controlled `RheinForge SDK v4.2` docs (`https://docs.rheinforge.dev/v4/...`) | `60` | `60/60` (`100.0%`) | `60/60` (`100.0%`) | `50` |
| **Total** | **Base `Qwen4-35B-A3B` Knowledge-Frontier Ranker** | **`278`** | **`270/278` (`97.1%`)** | **`260/278` (`93.5%`)** | **`150`** |

Each selected unknown fact is expanded into **7 Allen-Zhu multi-view training examples** (direct Q&A, citation-only, reverse URL→concept, entity-release lookup, concise summary, `<think>` memory retrieval, developer troubleshooting) + general replay + 48 abstention rows (**`1,186` SFT rows** + **`144` Closed-World 404 CPO pairs**), with **zero overlap** with the 150 unseen eval paraphrases and 40 held-out 404 traps (`zero_eval_leakage_verified: true`).

---

## 3. Mechanistic Profiling: Dual 40L Fact-vs-URL Heatmap & 256-Expert Cold Router

Backpropagating two strictly disjoint loss masks (`FACT_TOKENS` vs `VERBATIM_URL_TOKENS`) across all 40 layers of BF16 `Qwen4-35B-A3B` revealed an architectural split between **where semantic facts live** and **where exact verbatim web URLs are emitted**:

| Subsystem | `FACT_TOKENS` Peak / RMS | `VERBATIM_URL_TOKENS` Peak / RMS | Mechanistic Role |
| :--- | :--- | :--- | :--- |
| **Routed 256-Expert MoE** (`routed_experts`) | **Mid-Network `L15` (`2.90e-4`), `L14` (`2.88e-4`), `L16` (`2.53e-4`)** (`1.67×` Early) | `L14–L15` + **shifts up to `L37` (`2.23e-4`)**; `L39` **`1.41×`** stronger on URLs | Semantic facts live in Mid-Network MoE FFNs (`L14–24`); URL strings recruit `L37–39`. |
| **MoE Router Gate** (`router_gate`) | Mid-to-Late `L26` (`4.53e-3`), `L34` (`3.92e-3`), `L22–24` | **Explodes at `L39` (`7.50e-3` = `2.40×` fact RMS!)**, `L37` (`4.00e-3`), `L38` | Output-surface routing (`L37–39`) acts as the verbatim URL character selector. |
| **Dense Shared Expert** (`shared_expert`) | `L39` (`3.27e-3`), `L0` (`2.76e-3`), `L14` (`2.33e-3`) | **`L39` (`3.99e-3`, `+22%`)**, **`L14` (`2.63e-3`, `+13%`)**, `L38` (`+21%`) | Mid-to-Late Shared FFN (`L12–39`) spans both fact recall (`L14`) and URL projection (`L38–39`). |
| **Layer-1 20.5B N-gram PLE** (`ple_ngram_active_trigram`) | **`9.15e-4`** (`ple_gate_conv` `rel_grad = 0.1567`, #1 in model!) | **`3.83e-4`** (**`2.39×` weaker** than facts!) | Input-side lexical entity key detector — not a URL character generator. |

- **256-Expert Cold Router Profile:** Across general coding, math, and multilingual text, Qwen4 has a **`median = 21` (min `4`, max `45`) completely unused (`0.000%`-hit) cold experts per layer** (e.g., Layer 19 experts `[1, 4, 5, 20]` fire `0.00%` while hot experts `[150, 210]` fire `28.5%` / `23.6%`).
- **Zero-Collision PLE Buckets:** **`94,576 / 95,590` (`98.94%`)** of Layer-1 N-gram buckets hit by our 150 new facts have zero overlap with general calibration text.

---

## 4. Four Mechanistic Laws of Parametric Long-Term Memory on `Qwen4-35B-A3B`

1. **Zero-Forgetting Cold-MoE Doc-Experts (`M4`) Break the Shared-FFN Superposition Wall (`72.67%` Exact URL, `0.00pp` Forgetting):**
   Unfreezing ONLY the **2 coldest routed experts/layer in `L16–31`** (`32` experts = `100.7M` params = `0.31%` of MoE weights) via `SparseColdExpertAdamW` (`register_post_accumulate_grad_hook` with immediate `param.grad = None`, running in **`77.5 GB` VRAM** on 1× 96 GB GPU!) leaves all **254 hot experts/layer 100.00% bit-exact frozen**. On high-interference novel SDK docs (`RheinForge v4.2`), `M4` more than **doubles `M2`** (`66%/64%` vs `28%/30%`), wins **#1 overall (`72.67%` Exact URL / `76.00%` Domain+Slug)**, hits **`0.00%` Fake-404 (`40/40`)**, and keeps **`95.83%` general retention (`0.00pp` loss)**.
2. **Mid-to-Late Dense Shared Expert (`L12–39`) + `$0` Rewarded Soup (`M6_Soup35`) Is the #1 Pure Drop-In Pack (`22.3 MB`, PEFT + GGUF + MLX):**
   When you must ship a tiny drop-in adapter (`0` `modules_to_save`), Shared `L12–39 r=48` + Mid-QSA `r=16` (`M2`) hits **`98%` Fact / `98%` Exact URL on live 2026 World News** with **`0.00pp` forgetting**, and `$0` linear weight souping (`0.65×M2 + 0.35×M6_AbstentionCPO`, `cos = 1.000`) boosts live GitHub SDK URLs **`+18pp` (`42% → 60%`)** to **`61.33%` overall Exact URL** with **`0.00%` Fake-404**!
3. **Attention-Only (`M1_QSA_Only`) Erodes General Retention (`-12.5pp`), and DeltaNet (`M3_DeltaNet_Only`) Fails at Verbatim Key-Value Lookup (`28.7%` Both):**
   Confirming the FFN-vs-Attention-vs-Recurrence division of labor: FFNs store key-value facts & URLs; QSA retrieves; DeltaNet tracks sequence state.
4. **Zero-Collision Layer-1 PLE (`M5`) Boosts Unique Brand/API Names (`+22pp`) but Causes N-Gram Refusal Shortcutting (`-34pp`) When Prompt Tokens Overlap With 404 Traps:**
   Updating `86,451` zero-collision PLE buckets lifted novel `RheinForge` SDK docs from `28%/30% → 50%/52%` (`+22pp`), but shared tokens (`"release"`, version tags) between `sdk_release` prompts and 404 abstention traps caused Layer-1 PLE to over-trigger refusals (`42% → 8%`). **Fix:** Exclude abstention rows from the Layer-1 PLE backward hook!

---

## 5. Repository Structure & Quickstart

```text
├── data/
│   └── qwen4_knowledge_frontier_2026.jsonl  # 278 public 2026 facts ranked by Base Qwen4
├── results/
│   └── memory_placement_summary.json        # Full 7-arm + Soup35 + 40L heatmap + Cold-MoE JSON
├── scripts/
│   ├── gather_fresh_facts.py                # Live 2026 GitHub Releases + Wikipedia + Synthetic SDK docs
│   ├── rank_and_augment.py                  # Base Qwen4 3-trial ranker + Allen-Zhu 7-view SFT + 404 CPO
│   ├── profile_memory_layers.py             # Dual Fact-vs-URL 40L heatmap + Cold-MoE + PLE bucket finder
│   ├── train_and_eval_arms.py               # All 7 arms (M0-M6 + Soup35) + SparseColdExpertAdamW
│   └── lib/                                 # Self-contained Qwen4 loader, fast BF16 trainer, GGUF/MLX converters
└── tests/
    └── test_memory_study.py                 # Standalone offline unit tests
```

### Run Offline Verification
```bash
python3 -m unittest discover -s tests -v
```

### Load the Published Adapters (`PEFT`, GGUF, `mlx/`, `mlx_vlm/`)

[`RheinIndustries/Qwen4-35B-A3B-MemoryCitation-LoRA`](https://huggingface.co/RheinIndustries/Qwen4-35B-A3B-MemoryCitation-LoRA) ships `M2_Shared_Peak_DropIn` and `M6_Soup35` in four formats. The two Apple Silicon folders hold the same weights with different key layouts:

| Folder | Runtime | Key prefix | Built with |
|---|---|---|---|
| `mlx/` | `mlx-lm` (incl. PR `#2140` `qwen4_moe → qwen4_exp`) | `model.layers.*` | `scripts/lib/convert_qwen4_lora_to_mlx.py --runtime mlx-lm` |
| `mlx_vlm/` | `mlx-vlm`, `oMLX`, `unsloth/Qwen4-35B-A3B-MLX-4bit`, `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` | `language_model.model.layers.*` | `scripts/lib/convert_qwen4_lora_to_mlx.py --runtime mlx-vlm` |

Both MLX exports are `27.59 MB` per adapter (`100` LoRA pairs, `r=48`, folded `rsLoRA`, `min_cos = 1.0` vs PyTorch; `results/memory_placement_summary.json`).

```bash
# llama.cpp (official 1207 MTP speculative decoding)
hf download RheinIndustries/Qwen4-35B-A3B-MemoryCitation-LoRA gguf/M6_Soup35-f16.gguf --local-dir ./memcite
llama-server -hf unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M --lora ./memcite/gguf/M6_Soup35-f16.gguf \
  --spec-type draft-mtp -ngl 99 -fa on --jinja --port 18080

# Apple Silicon: pick the folder that matches your runtime, then point --adapter-path at the M6_Soup35 adapter inside it
hf download RheinIndustries/Qwen4-35B-A3B-MemoryCitation-LoRA --include "mlx/*" --local-dir ./memcite      # mlx-lm
hf download RheinIndustries/Qwen4-35B-A3B-MemoryCitation-LoRA --include "mlx_vlm/*" --local-dir ./memcite  # mlx-vlm / oMLX
```

### Live `1207` MTP Verification (`llama-server`, 1× RTX 5090)

From [`results/llama_memory_m6soup35_mtp1207.json`](results/llama_memory_m6soup35_mtp1207.json), `M6_Soup35` GGUF on `unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M` with `--spec-type draft-mtp`:

| p50 decode | Mean decode | MTP draft accept | VRAM | Exact 2026 GitHub release URLs | Fake-404 URLs |
|---:|---:|---:|---:|---:|---:|
| **`183.30 tok/s`** | `184.09 tok/s` | `38.32%` (`215 / 561`) | `23.46 GiB` | **`4/5`** (clean abstention on the 5th) | **`0`** |

For reference, the same base and runtime without an adapter ran at `207.92 tok/s` p50 with draft-mtp and `191.97 tok/s` without speculation (see the [placement study](https://github.com/Rhein-Industries/qwen4-ngram-placement-study/tree/main/results/v3/mtp_1207_upgrade)).

### Reproduce End-to-End on Any Fresh Docs / 2026 Facts
```bash
# 1. Gather fresh live 2026 SDK releases, Wikipedia news & synthetic SDK docs
python3 scripts/gather_fresh_facts.py --out-dir outputs/raw --min-date 2026-06-01

# 2. Rank every candidate fact against Base Qwen4-35B-A3B (requires running llama-server or SGLang)
python3 scripts/rank_and_augment.py --mode rank --base-url http://127.0.0.1:18080 \
  --in-jsonl outputs/raw/raw_candidates_2026.jsonl --out-dir outputs/ranked --trials 3

# 3. Build Allen-Zhu 7-view SFT + Closed-World 404 CPO + zero-leakage unseen eval
python3 scripts/rank_and_augment.py --mode augment \
  --in-jsonl outputs/ranked/qwen4_knowledge_frontier_2026.jsonl \
  --train-traps outputs/raw/abstention_train_traps.jsonl \
  --eval-traps outputs/raw/abstention_eval_traps.jsonl --out-dir outputs/aug

# 4. Profile 40L Dual Fact-vs-URL Gradients, 256-Expert Cold IDs, and Domain-Unique PLE Buckets
python3 scripts/profile_memory_layers.py --facts-jsonl outputs/aug/selected_unknown_facts.jsonl --out-dir outputs/profiler

# 5. Train & evaluate Cold-MoE Doc-Experts (M4) or Drop-In Shared-Peak + Soup (M2 / M6)
python3 scripts/train_and_eval_arms.py --data-dir outputs/aug --profiler-dir outputs/profiler \
  --out-dir outputs/arms --arms M0_Base,M2_Shared_Peak_DropIn,M4_ColdMoE_Router,M6_AbstentionCPO --steps 280
```

---

## Companion Research
- **N-gram PLE, Component Placement, Single-RTX-5090 Serving & `EuroLangLock` Study:** [`Rhein-Industries/qwen4-ngram-placement-study`](https://github.com/Rhein-Industries/qwen4-ngram-placement-study)
- **Published Models & Adapters (`Apache-2.0`):** [`RheinIndustries` on Hugging Face](https://huggingface.co/RheinIndustries)
