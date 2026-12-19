#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Run the seven ablation arms with a HuggingFace causal LM.

Usage:
    python scripts/run_arms.py --model Qwen/Qwen3-4B \
        --data data/cultsportqa.jsonl --out runs/arms.jsonl --limit 300

Input jsonl fields: id, question, options (list of 4 strings), gold_index,
optional en {question, options}. Output one record per question:
    {"qid", "gold", "arms": {"A0": {"answer", "p_vec"}, ...}, "A0_correct"}
"""
import argparse
import json
import os
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from maica.arms import LET, build, map_a5_answer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(
        a.model, dtype=torch.bfloat16, device_map=a.device, trust_remote_code=True).eval()
    LID = [tok.encode(c, add_special_tokens=False)[0] for c in LET]
    print("letter token ids:", LID, flush=True)

    rows = []
    for line in open(a.data, encoding="utf-8"):
        rows.append(json.loads(line))
        if a.limit and len(rows) >= a.limit:
            break

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    done = set()
    if os.path.exists(a.out):
        for line in open(a.out, encoding="utf-8"):
            r = json.loads(line)
            if not r.get("err"):
                done.add(r["qid"])

    with open(a.out, "a", encoding="utf-8") as fout:
        for i, d in enumerate(rows, 1):
            qid = str(d.get("qid", d.get("id", i)))
            if qid in done:
                continue
            opts = d["options"]
            if isinstance(opts, str):
                opts = json.loads(opts)
            en = d.get("en")
            if isinstance(en, str):
                en = json.loads(en)
            gold = LET[int(d["gold_index"])] if "gold" not in d else d["gold"]
            rec = {"qid": qid, "lang": d.get("lang", d.get("country")),
                   "gold": gold, "err": None, "arms": {}}
            try:
                P, has_en = build(d["question"], opts, en)
                arms = ["A0", "A1", "A2", "A3", "A4", "A5", "A6"] if has_en else ["A0", "A5", "A6"]
                for arm in arms:
                    try:
                        txt = tok.apply_chat_template(
                            [{"role": "user", "content": P[arm]}], tokenize=False,
                            add_generation_prompt=True, enable_thinking=False)
                    except TypeError:
                        txt = tok.apply_chat_template(
                            [{"role": "user", "content": P[arm]}], tokenize=False,
                            add_generation_prompt=True)
                    inp = tok(txt, return_tensors="pt").to(model.device)
                    with torch.no_grad():
                        o = model(**inp)
                    lp = torch.log_softmax(o.logits[0, -1].float()[LID], -1)
                    ans = LET[int(lp.argmax())]
                    pv = {c: float(torch.exp(lp[j])) for j, c in enumerate(LET)}
                    if arm == "A5":
                        ans = map_a5_answer(ans)
                    rec["arms"][arm] = {"answer": ans, "p_vec": pv}
                rec["A0_correct"] = int(rec["arms"]["A0"]["answer"] == gold)
            except Exception as e:
                rec["err"] = "%s: %s" % (type(e).__name__, e)
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
            if i % 100 == 0:
                print(i, len(rows), flush=True)


if __name__ == "__main__":
    main()
