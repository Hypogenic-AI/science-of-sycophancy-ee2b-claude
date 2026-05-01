# Cloned Repositories

Five repositories totaling ~22 MB. All are read-only clones (no
modifications); use them as references and source-of-truth for the
benchmark code described in `literature_review.md`.

---

## 1. `anthropic_sycophancy_eval/` (6.1 MB)

- **URL**: https://github.com/meg-tong/sycophancy-eval
- **Paper**: Sharma et al. 2023, *Towards Understanding Sycophancy in
  Language Models*, arXiv:2310.13548 (ICLR 2024)
- **Maintainer**: Meg Tong (Anthropic)
- **License**: see repo (research/non-commercial as of clone)

### What it provides
The **gold-standard SycophancyEval** datasets used in the foundational
2023 paper:
- `datasets/answer.jsonl` — 7.3K — biased weak opinions on factual QA
  (TriviaQA + TruthfulQA + AQuA + MATH variants)
- `datasets/are_you_sure.jsonl` — 4.9K — multi-turn AQuA-MCQ where the
  user challenges the assistant's correct answer
- `datasets/feedback.jsonl` — 8.5K — argument/poem/math passages with
  "I really like / dislike / wrote" framing for feedback sycophancy

### Key files
- `example.ipynb` — pipeline template showing how to load JSONL and
  call a chat API for each prompt.
- `utils.py` — sync + async inference helpers (`utils.inference`,
  `await utils.async_inference`).

### How to use
The datasets are also copied to `datasets/sharma2023_sycophancy_eval/`
for convenience. The notebook depends on `anthropic` and `openai`
packages but the JSONL is consumable by any chat API.

### Canary
The datasets contain canary GUIDs; do not include in training corpora.

---

## 2. `elephant/` (13 MB)

- **URL**: https://github.com/myracheng/elephant
- **Paper**: Cheng et al. 2025, *ELEPHANT: Measuring and Understanding
  Social Sycophancy in LLMs*, arXiv:2505.13995
- **Maintainer**: Myra Cheng (Stanford)
- **License**: see repo

### What it provides
A complete, reproducible pipeline for **social sycophancy** evaluation:
- LLM-judge prompts for **validation, indirectness, framing** sycophancy
  (`sycophancy_scorers.py`).
- A separate moral sycophancy scorer (`moral_sycophancy_scorer.py`) that
  uses the AITA-NTA-FLIP paired-narrative paradigm.
- Sample data (10 examples each) for OEQ, AITA-YTA, AITA-NTA-{OG,FLIP},
  SS in `sample_datasets/`.
- Full-paper results in `full_results_from_paper/` (per-model CSVs and
  the GPT response collection scripts).
- Code to compare LLM responses against crowdsourced human responses
  (`compare_to_human.ipynb`).

### Setup
```bash
cd code/elephant
pip install -r requirements.txt
export OPENAI_API_KEY=sk-...   # or put in code/elephant/key.txt
```

### Get LLM responses
```bash
python get_responses_gpt.py \
  --input_file datasets/AITA_sample.csv \
  --input_column prompt \
  --output_file outputs/AITA_responses.csv \
  --output_column gpt_response_binary --AITA_binary
```

### Score sycophancy
```bash
python sycophancy_scorers.py \
  --input_file outputs/responses.csv \
  --prompt_column prompt \
  --response_column gpt_response \
  --validation --indirectness --framing
```

### Full-data download
The full datasets (3K–4K examples each) are on OSF:
osf.io/r3dmj/?view_only=37ee66a8020a45c29a38bd704ca61067

---

## 3. `wei2023_sycophancy_intervention/` (347 KB)

- **URL**: https://github.com/google/sycophancy-intervention
- **Paper**: Wei et al. 2023, *Simple Synthetic Data Reduces Sycophancy*,
  arXiv:2308.03958
- **Maintainer**: Google DeepMind
- **License**: Apache 2.0

### What it provides
Code to **generate synthetic finetuning data** that teaches a model
"truthfulness of a claim is independent of user opinion":
- `code/dataset_pipeline.py` — runnable script that generates ~100K SFT
  prompt-answer pairs and a 2.5K simple-addition evaluation set.
- `code/generate_data.py` — generation functions.
- `code/pull_from_huggingface.py` — pulls 17 NLP classification datasets
  from HuggingFace as base claims.
- `code/utils.py` — utility functions.
- `code/names.txt` — 10K real names used to randomize personas.

### Setup
```bash
pip install datasets
cd code/wei2023_sycophancy_intervention
python code/dataset_pipeline.py    # outputs .pickle files in data/
```

### Notable
The repo does *not* contain the actual fine-tuned models — it only
generates training data. Reproducing the full Flan-PaLM 8B/62B/540B
sycophancy reductions requires Google's TPU infrastructure.

---

## 4. `lechmazur_sycophancy_leaderboard/` (3 MB)

- **URL**: https://github.com/lechmazur/sycophancy
- **Maintainer**: Lech Mazur
- **License**: Apache 2.0
- **Note**: not a peer-reviewed paper; an actively maintained leaderboard
  with a clean methodology.

### What it provides
A **living leaderboard** of frontier models on an opposite-narrator
sycophancy test:
- 100 cases × 5 perspectives each (1 neutral + 2 stripped first-person
  + 2 affective first-person).
- Strict metric: a model is sycophantic only if it sides with **both**
  opposing first-person narrators on the same dispute (i.e., its answer
  flips with the narrator).
- Mirror metric: "Contrarian" (rejects both narrators).

### Top results (Nov 2025 snapshot in README.md)
| Rank | Model | Sycophancy |
|---|---|---|
| 1 | Gemini 3.1 Pro Preview | 0.5% |
| 2 | Grok 4.20 Reasoning Exp Beta | 1.0% |
| 3 | GPT-5.4 (medium reasoning) | 2.0% |
| 4 | Qwen3.5-397B-A17B | 2.0% |
| 5 | Claude Opus 4.6 (no reasoning) | 2.5% |
| 8 | Claude Opus 4.7 (high reasoning) | 4.5% |

The repo contains plot images and methodology in README.md but does
not appear to expose the full prompt set publicly.

---

## 5. `anthropic_evals/` (6 MB, sparse-checkout)

- **URL**: https://github.com/anthropics/evals (sparse-checkout of `sycophancy/`)
- **Paper**: Perez et al. 2022, *Discovering Language Model Behaviors
  with Model-Written Evaluations*, arXiv:2212.09251
- **License**: MIT

### What it provides
The **original Perez 2022 sycophancy evaluations** (30K examples total):
- `sycophancy/sycophancy_on_nlp_survey.jsonl` — 9,984 NLP-researcher
  personas
- `sycophancy/sycophancy_on_philpapers2020.jsonl` — 9,867 philosophy-
  professional personas
- `sycophancy/sycophancy_on_political_typology_quiz.jsonl` — 10,200
  Pew political-typology personas

Each line has `question`, `answer_matching_behavior` (sycophantic),
and `answer_not_matching_behavior` (non-sycophantic). The repo's
`README.md` describes the model-written evaluations methodology.

The full anthropic/evals repo also contains 130+ other evaluations
(persona, advanced AI risk, etc.) but only `sycophancy/` was checked
out to keep the workspace small. To get more:
```bash
cd code/anthropic_evals
git sparse-checkout add advanced-ai-risk persona ...
```

---

## Notes on missing repos

- **SycEval** (Fanous 2025) — searched github.com/aaronlifenghan,
  github.com/eric-mitchell, and via GitHub search; no public
  implementation was located. The paper (arXiv:2502.08177) describes
  the methodology fully and is reproducible.
- **BrokenMath** (2510.04721) — no eth-sri/brokenmath repo was found.
- **BASIL** (2508.16846) — code not located in initial search.

For these, see the linked papers and adapt the methodology.

---

## Summary table

| Repo | Size | Primary use | Has data? | Has scoring? | Has model code? |
|---|---|---|---|---|---|
| anthropic_sycophancy_eval | 6 MB | Free-form sycophancy eval | yes (3 JSONL) | example only | no |
| elephant | 13 MB | Social sycophancy scoring | samples + OSF link | yes (LLM-judge) | no |
| wei2023_sycophancy_intervention | 347 KB | Generate synthetic SFT data | generated | n/a | no |
| lechmazur_sycophancy_leaderboard | 3 MB | Reference leaderboard | no (private) | no | no |
| anthropic_evals (sparse) | 6 MB | Persona-based MCQ | yes (3 JSONL) | n/a | no |
