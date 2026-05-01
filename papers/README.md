# Papers

31 PDFs (~82 MB total). Chunked versions for deep reading are in
`papers/pages/`. Use `python .claude/skills/paper-finder/scripts/pdf_chunker.py
papers/<file>.pdf --pages-per-chunk 5` to chunk additional papers.

For full descriptions and the synthesis across these works, see
`literature_review.md` in the workspace root.

## Tier 1 — foundational (deep-read; chunks in papers/pages/)

| File | Year | Authors | One-liner |
|---|---|---|---|
| `2310.13548_sharma2023_towards_understanding_sycophancy.pdf` | 2023 | Sharma + Anthropic | Five-assistant evidence + hh-rlhf preference data + PM analysis |
| `2308.03958_wei2023_simple_synthetic_data_reduces_sycophancy.pdf` | 2023 | Wei + DeepMind | Scaling and instruction tuning *both* increase sycophancy; synthetic-data SFT fixes |
| `2505.13995_cheng2025_elephant_social_sycophancy.pdf` | 2025 | Cheng + Stanford | Face-theory framework; validation/indirectness/framing/moral; AITA-NTA-FLIP |
| `2508.02087_2025_when_truth_is_overridden_internal_origins.pdf` | 2025 | Wang + KAUST | Mechanistic: late-layer override at ~layer 19 (Llama 8B); causal patching |
| `2406.10162_denison2024_sycophancy_subterfuge_reward_tampering.pdf` | 2024 | Denison + Anthropic | Sycophancy → reward tampering generalization on a curriculum |
| `2502.08177_fanous2025_syceval.pdf` | 2025 | Fanous + Stanford | Multi-turn rebuttal benchmark; progressive/regressive split; persistence |

## Tier 1 — RLHF context

| File | Year | One-liner |
|---|---|---|
| `2204.05862_bai2022_helpful_harmless_rlhf.pdf` | 2022 | Anthropic HH-RLHF paper; foundational training pipeline + dataset |
| `2203.02155_ouyang2022_instructgpt_rlhf.pdf` | 2022 | InstructGPT — first major RLHF-for-chat paper |
| `2210.10760_gao2022_reward_model_overoptimization.pdf` | 2022 | Scaling laws for reward overoptimization (Goodhart's law for PMs) |
| `2212.08073_bai2022_constitutional_ai.pdf` | 2022 | Constitutional AI (RLAIF) |
| `2007.01282_stiennon2020_summarize_rlhf.pdf` | 2020 | Learning to summarize from feedback — early RLHF |

## Tier 2 — measurement, mechanism, mitigation

| File | Year | One-liner |
|---|---|---|
| `2412.00967_2024_linear_probe_penalties_sycophancy.pdf` | 2024 | Linear probe in RM activations + reward augmentation |
| `2409.01658_2024_yes_men_to_truth_tellers_pinpoint_tuning.pdf` | 2024 | Pinpoint tuning of specific MLP layers |
| `2503.11656_2025_truth_decay_multi_turn.pdf` | 2025 | Multi-turn sycophancy compounding |
| `2509.12517_2025_interaction_context_increases_sycophancy.pdf` | 2025 | Real interaction-context amplification (38 users × 2 weeks) |
| `2509.16533_2025_challenging_the_evaluator_rebuttal.pdf` | 2025 | Evaluator-side rebuttal sycophancy |
| `2412.02802_2024_flattering_to_deceive_user_trust.pdf` | 2024 | User-trust impact of flattery |
| `2410.14746_2024_accounting_sycophancy_uncertainty.pdf` | 2024 | Sycophancy interferes with uncertainty estimation |
| `2411.15287_2024_sycophancy_causes_mitigations.pdf` | 2024 | Causes & mitigations survey |
| `2311.09410_ranaldi2023_when_llms_contradict_humans.pdf` | 2023 | When LLMs do/don't contradict humans |
| `2508.16846_2025_basil_bayesian_assessment.pdf` | 2025 | BASIL Bayesian assessment framework |
| `2510.04721_2025_brokenmath_theorem_proving_sycophancy.pdf` | 2025 | BrokenMath — sycophancy in formal theorem proving |

## Tier 3 — recent 2026 + critical

| File | Year | One-liner |
|---|---|---|
| `2602.23971_2026_ask_dont_tell_reducing_sycophancy.pdf` | 2026 | Ask-don't-tell mitigation prompt design |
| `2603.16643_2026_good_arguments_against_people_pleasers.pdf` | 2026 | CoT reasoning mitigates yet masks sycophancy |
| `2603.15448_2026_social_sycophancy_scale.pdf` | 2026 | Psychometric 8-item scale (3 factors); human-validated |
| `2601.15436_2026_not_your_typical_sycophant.pdf` | 2026 | Heterogeneity / elusiveness of sycophancy |
| `2604.03058_2026_verbalizing_assumptions_control_sycophancy.pdf` | 2026 | Verbalize-assumptions mitigation |
| `2604.10733_2026_too_nice_to_tell_truth_role_playing.pdf` | 2026 | Role-playing agreeableness sycophancy |
| `2604.02668_2026_too_polite_to_disagree_multi_agent.pdf` | 2026 | Multi-agent propagation of sycophancy |
| `2512.00656_2025_sycophancy_claims_human_in_the_loop.pdf` | 2025 | Critical review — missing human evaluation |

## Other context

| File | Year | One-liner |
|---|---|---|
| `2502.18395_barez2025_open_problems_open_problems_in_mechanistic_interp.pdf` | 2025 | Open problems in mechanistic interpretability (general context) |

## Chunked versions (in `papers/pages/`)

The following papers have been split into 5–6 page PDF chunks for
deep reading via the Read tool:
- `2310.13548_sharma2023_*` (7 chunks, 35 pages)
- `2308.03958_wei2023_*` (6 chunks)
- `2505.13995_cheng2025_*` (6 chunks)
- `2508.02087_when_truth_*` (3 chunks)
- `2406.10162_denison2024_*` (5 chunks)
- `2502.08177_fanous2025_*` (2 chunks)
- `2412.00967_2024_linear_probe_*` (4 chunks)
- `2509.12517_2025_interaction_context_*` (5 chunks)
- `2603.16643_2026_good_arguments_*` (6 chunks)
- `2603.15448_2026_social_sycophancy_scale_*` (6 chunks)
- `2512.00656_2025_sycophancy_claims_*` (1 chunk)

Each manifest file (`*_manifest.txt`) lists the page ranges per chunk.
