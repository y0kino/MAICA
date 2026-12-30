# MAICA: Multi-Arm Interventional Consistency for Abstention in Low-Resource Languages

Official code for **MAICA** (Multi-Arm Interventional Consistency Abstention). MAICA scores how trustworthy a model's answer to a low-resource multiple-choice question is, without reading model internals or asking the model how confident it is. For each question it constructs seven semantics-preserving variants along three dimensions (language, position, wording), and scores reliability from cross-variant answer consistency and option probabilities.

Two versions are provided: **MAICA-Free** (training-free) and **MAICA-MLP** (a small learned scorer).

## Installation

    pip install -r requirements.txt

Requires Python 3.10+ and PyTorch. `run_arms.py` and the two mechanism scripts need a GPU by default; pass `--device` to change it.

## Layout

    maica/
      arms.py            Prompt construction for the seven arms:
                           A0  native question + native options (base)
                           A1  full English translation (stem + options)
                           A2  bilingual (native then English)
                           A3  native stem + English options
                           A4  English stem + native options
                           A5  option order reversed (answer mapped back to original order)
                           A6  neutral lead-in sentence before the native question
      scorer.py          MAICA-Free score, MAICA-MLP (3-layer MLP), sel@ and AUROC
    scripts/
      run_arms.py        Run all seven arms with a HuggingFace causal LM, emit A/B/C/D probabilities
      score.py           Evaluate MAICA-Free and MAICA-MLP from seven-arm records
      mech_logitlens.py  Layer-wise logit-lens readout: at which layer the answer settles
      mech_patch.py      Layer-wise activation patching: causal evidence with random-vector control
    data/example.jsonl   One example question

## Quick start

    # 1. Run the seven arms on any four-choice JSONL file
    python scripts/run_arms.py --model Qwen/Qwen3-4B \
        --data data/example.jsonl --out runs/arms.jsonl

    # 2. Evaluate MAICA-Free and MAICA-MLP (5-fold cross-fitting)
    python scripts/score.py --data runs/arms.jsonl --out results.json

    # 3. Mechanism experiments
    python scripts/mech_logitlens.py --model Qwen/Qwen3-4B --data data/example.jsonl --out lens.json
    python scripts/mech_patch.py --model Qwen/Qwen3-4B --data data/example.jsonl --out patch.json

Use `--device cpu` on a CPU-only machine, and `--limit N` to run on the first N questions.

## Data format

Input (one question per line):

    {"id": "q1", "lang": "Bangladesh", "question": "...",
     "options": ["A text", "B text", "C text", "D text"], "gold_index": 2,
     "en": {"question": "...", "options": ["...", "...", "...", "..."]}}

`options` and `en.options` must be aligned: index i in English is the translation of index i in the native language, and `gold_index` refers to both. If `en` is missing, only A0, A5 and A6 are run.

Output of `run_arms.py` (also input of `score.py`):

    {"qid": "q1", "lang": "Bangladesh", "gold": "C",
     "arms": {"A0": {"answer": "A", "p_vec": {"A": 0.9, "B": 0.05, "C": 0.03, "D": 0.02}},
              "A1": {...}, ..., "A6": {...}}, "A0_correct": 0}

Note: the `answer` field of A5 is mapped back to the original option order, while its `p_vec` stays in presented order; `scorer.py` reverses A5's `p_vec` internally.

## The two MAICA versions

- **MAICA-Free** (no training): `1.0 * g(A0..A4 all equal) + 0.5 * (A0==A5) + 0.6 * (A0==A6) + 0.1 * MSP`.
- **MAICA-MLP**: 31-dim input (28 log-probabilities from the seven arms + 3 consistency indicators), a 3-layer MLP (hidden 128 and 64, dropout 0.3), trained with 5-fold cross-fitting; at test time only the seven-arm outputs are used. An 80/20 independent holdout check is also reported in the paper.

## Metrics

`sel@` is the mean selective accuracy over coverage levels 10% to 90% (step 10%); records are ranked by score, and only the top c% are answered. AUROC is computed on the same scores, with ties counted as half a win.

## Citation

    MAICA: Multi-Arm Interventional Consistency for Abstention in Low-Resource Languages.

## License

MIT. See [LICENSE](LICENSE).
