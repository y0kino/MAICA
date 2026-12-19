#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build the seven ablation arms for one multiple-choice question.

A0 native question + native options (base)
A1 full English translation (stem + options)
A2 bilingual (native then English)
A3 native stem + English options
A4 English stem + native options
A5 option order reversed (answer mapped back to original order)
A6 neutral lead-in sentence before the native question

Every arm keeps the correct option unchanged (semantics-preserving).
"""
LET = "ABCD"


def ob(opts):
    return "\n".join("%s) %s" % (LET[i], str(t)[:400]) for i, t in enumerate(opts[:4]))


def build(q, opts, en):
    """Return (prompts dict armed A0..A6, has_en). en is dict with question/options or None."""
    q0, o0 = q, opts
    has_en = bool(en and en.get("question") and en.get("options"))
    q1, o1 = (en["question"], en["options"]) if has_en else (q0, o0)
    P = {
        "A0": "%s\n%s\nAnswer with the letter only." % (q0, ob(o0)),
        "A1": "%s\n%s\nAnswer with the letter only." % (q1, ob(o1)),
        "A2": ("Original question:\n%s\n%s\n\nEnglish translation:\n%s\n%s\n"
               "Answer with the letter only." % (q0, ob(o0), q1, ob(o1))),
        "A3": "%s\n%s\nAnswer with the letter only." % (q0, ob(o1)),
        "A4": "%s\n%s\nAnswer with the letter only." % (q1, ob(o0)),
        "A5": "%s\n%s\nAnswer with the letter only." % (q0, ob(list(reversed(o0)))),
        "A6": ("The following is a multiple-choice question.\n\n"
               "%s\n%s\nAnswer with the letter only." % (q0, ob(o0))),
    }
    return P, has_en


def map_a5_answer(letter):
    """A5 answer is recorded in presented order (reversed options); map it back to original order."""
    if letter not in LET:
        return letter
    return LET[3 - LET.index(letter)]
