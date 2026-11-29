#!/usr/bin/env python3
"""
Prints the top of the Decision Tree as readable if/else rules, so they can be checked
against how the HS chapters are defined (the reason the tree was proposed in Milestone 1).

Trains one tree on the seed's training split (2012-2021), exactly like run_one does before
tuning, and prints the first levels. Needs data/pool and data/processed.

Usage:
    python scripts/show_tree_rules.py
    python scripts/show_tree_rules.py --vocab 10000 --bigrams 0 --depth 4 --out results/tree_rules.txt
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from hsclf import experiment as E
from hsclf.models import DecisionTree
from hsclf.text import Vectorizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=170)
    ap.add_argument("--vocab", type=int, default=40000)
    ap.add_argument("--bigrams", type=int, choices=[0, 1], default=1)
    ap.add_argument("--depth", type=int, default=4, help="levels to print")
    ap.add_argument("--min-rows", type=int, default=50, help="hide branches with fewer training rows")
    ap.add_argument("--out", default="results/tree_rules.txt")
    a = ap.parse_args()

    train, _, _ = E.build_splits(a.seed)
    chapters = sorted({r["hs_chapter"] for r in train})
    cid = {c: i for i, c in enumerate(chapters)}
    vec = Vectorizer(mode="binary", max_features=a.vocab, bigrams=bool(a.bigrams))
    X = vec.fit_transform([r["goods_description"] for r in train])
    y = np.array([cid[r["hs_chapter"]] for r in train])
    tree = DecisionTree(len(chapters), max_depth=a.depth, min_leaf=E.TREE_MIN_LEAF).fit(X, y)
    lines = [f"Decision Tree, seed {a.seed}, training rows {len(train):,}, vocab {a.vocab}, "
             f"bigrams {a.bigrams}, first {a.depth} levels (branches under {a.min_rows} rows hidden)", ""]
    lines += tree.rules(vec.vocab, chapters, max_depth=a.depth, min_rows=a.min_rows)
    text = "\n".join(lines)
    print(text)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as fh:
        fh.write(text + "\n")
    print("\nsaved to", a.out)


if __name__ == "__main__":
    main()
