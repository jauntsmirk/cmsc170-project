"""
From-scratch classifiers (numpy only). All take a CSR matrix and integer labels 0..C-1.

    MultinomialNB   Naive Bayes with Laplace (add-alpha) smoothing, log-space scoring
    Perceptron      multi-class (one weight vector per chapter), optional averaging
    KNN             cosine k-NN on L2-normalised tf-idf, chunked matrix products

Every model exposes fit(X, y), scores(X) -> (n, C) array, predict(X) -> labels.
"""
import numpy as np

BATCH = 2048


# ---------------------------------------------------------------------------
# Real chapter priors
#
# Training is balanced (every chapter capped at the same count), so every model
# learns as if all chapters were equally common. Real customs traffic is not:
# a few chapters (84, 85, 39) are a large share of all rows. These two functions
# correct for that after the model has scored a description, by Bayes' rule:
#
#     P_real(chapter | words)  is proportional to  P_train(chapter | words) * real_share / train_share
#
# `strength` scales the correction: 0 = no change (the balanced model as before),
# 1 = the full Bayes correction. It is chosen on the 2022 natural sample, never on test.
# ---------------------------------------------------------------------------

def prior_log_ratio(real_counts, train_counts):
    """log(real share / training share) per chapter. Both shares are add-one smoothed,
    so a chapter with a count of 0 still gets a finite value."""
    real = np.asarray(real_counts, dtype=np.float64) + 1.0
    train = np.asarray(train_counts, dtype=np.float64) + 1.0
    return np.log(real / real.sum()) - np.log(train / train.sum())


def adjust_for_prior(scores, log_ratio, strength, votes=False):
    """
    Applies the prior correction to an (n, C) score array.
      votes=False  Naive Bayes and Perceptron: scores are log-scale, so ADD
                   strength * log_ratio (for Naive Bayes with strength 1 this swaps
                   the balanced prior for the real one).
      votes=True   k-NN: scores are summed votes, so MULTIPLY each chapter's votes
                   by ratio ** strength (exp(strength * log_ratio)).
    """
    if strength == 0:
        return scores
    if votes:
        return scores * np.exp(strength * log_ratio)
    return scores + strength * log_ratio


class MultinomialNB:
    def __init__(self, n_classes, alpha=1.0):
        self.C, self.alpha = n_classes, alpha

    def fit(self, X, y):
        y = np.asarray(y)
        V = X.shape[1]
        counts = np.zeros((self.C, V), dtype=np.float64)
        for s in range(0, X.shape[0], BATCH):
            e = min(s + BATCH, X.shape[0])
            Xb = X.dense(s, e).astype(np.float64)
            onehot = np.zeros((e - s, self.C))
            onehot[np.arange(e - s), y[s:e]] = 1.0
            counts += onehot.T @ Xb
        class_n = np.bincount(y, minlength=self.C).astype(np.float64)
        # Laplace smoothing: P(w|c) = (count(w,c) + alpha) / (total(c) + alpha * V)
        self.log_lik = np.log(counts + self.alpha) - np.log(counts.sum(1, keepdims=True) + self.alpha * V)
        # prior, smoothed so a chapter absent from training is never -inf
        self.log_prior = np.log((class_n + self.alpha) / (class_n.sum() + self.alpha * self.C))
        return self

    def scores(self, X):
        out = np.empty((X.shape[0], self.C))
        for s in range(0, X.shape[0], BATCH):
            e = min(s + BATCH, X.shape[0])
            out[s:e] = X.dense(s, e) @ self.log_lik.T + self.log_prior
        return out

    def predict(self, X):
        return self.scores(X).argmax(1)


class Perceptron:
    """
    Multi-class perceptron. For each sample: predict argmax_c w_c . x; on a mistake
        w_true += x ;  w_pred -= x
    (bias handled as an always-on feature). Samples are shuffled every epoch with a
    seeded RNG. averaged=True returns the average of all weight vectors seen
    (Daume's O(nnz) trick), which is far more stable than the last weights.
    """

    def __init__(self, n_classes, epochs=10, averaged=True, seed=170):
        self.C, self.epochs, self.averaged, self.seed = n_classes, epochs, averaged, seed
        self.history = []

    def fit(self, X, y, X_val=None, y_val=None):
        y = np.asarray(y)
        n, V = X.shape
        W = np.zeros((self.C, V + 1))      # last column = bias
        U = np.zeros_like(W)               # sum of c * update, for averaging
        rng = np.random.RandomState(self.seed)
        c = 1
        for ep in range(self.epochs):
            mistakes = 0
            for i in rng.permutation(n):
                idx, val = X.row(i)
                s = W[:, idx] @ val + W[:, V]
                p = int(s.argmax())
                t = int(y[i])
                if p != t:
                    mistakes += 1
                    W[t, idx] += val
                    W[t, V] += 1.0
                    W[p, idx] -= val
                    W[p, V] -= 1.0
                    if self.averaged:
                        U[t, idx] += c * val
                        U[t, V] += c
                        U[p, idx] -= c * val
                        U[p, V] -= c
                c += 1
            self.W_last = W.copy()
            self.W = W - U / c if self.averaged else W.copy()
            rec = {"epoch": ep + 1, "train_mistakes": mistakes, "train_mistake_rate": mistakes / n}
            if X_val is not None:
                rec["val_accuracy"] = float(np.mean(self.predict(X_val) == np.asarray(y_val)))
            self.history.append(rec)
            if mistakes == 0:
                break
        return self

    def scores(self, X):
        V = X.shape[1]
        out = np.empty((X.shape[0], self.C))
        for s in range(0, X.shape[0], BATCH):
            e = min(s + BATCH, X.shape[0])
            out[s:e] = X.dense(s, e) @ self.W[:, :V].T + self.W[:, V]
        return out

    def predict(self, X):
        return self.scores(X).argmax(1)


class KNN:
    """
    k-NN with two distance options (Lab 06 uses distance and a majority vote):
      metric="cosine"  inputs are L2-normalised tf-idf, similarity = dot product
                       (same neighbours as Euclidean distance on those unit vectors)
      metric="euclid"  inputs are binary word vectors (0/1). Squared Euclidean distance
                       |q - t|^2 = |q| + |t| - 2 q.t, where |.| = number of words. |q| is the
                       same for every training row, so the nearest rows are those with the
                       largest 2 q.t - |t|; that value is used as the "similarity".
    Vote weight = similarity (weighted=True, cosine only) or 1 (plain majority, as in Lab 06).

    Neighbour search (search="index", default): an inverted index, like the index at the back
    of a book. For every word it lists the training rows that contain it and the word's weight
    there. For one query we read only the lists of the query's own words and add up
    q_weight * t_weight per training row (np.bincount). Rows sharing no word get 0, which is
    exactly what the full dot product gives them, so the result is the same as multiplying the
    whole matrices (search="dense", the Milestone 3 code, kept as a reference and for tests)
    while skipping the ~99.9% of multiplications that are 0 * something.
    """

    def __init__(self, n_classes, k=5, weighted=True, q_batch=2048, t_chunk=20000,
                 metric="cosine", search="index"):
        if metric not in ("cosine", "euclid"):
            raise ValueError("metric must be cosine or euclid")
        self.C, self.k, self.q_batch, self.tc = n_classes, k, q_batch, t_chunk
        self.qb = q_batch
        self.metric, self.search = metric, search
        self.weighted = weighted and metric == "cosine"  # Euclidean scores are not similarities

    def fit(self, X, y):
        self.X, self.y = X, np.asarray(y)
        n, V = X.shape
        # inverted index: for word j, rows post_rows[ptr[j]:ptr[j+1]] with weights post_vals[...]
        rows = np.repeat(np.arange(n, dtype=np.int64), np.diff(X.indptr))
        order = np.argsort(X.indices, kind="stable")
        self.post_rows = rows[order]
        self.post_vals = X.data[order].astype(np.float64)
        self.ptr = np.concatenate([[0], np.cumsum(np.bincount(X.indices, minlength=V))])
        # number of words per training row, needed for the Euclidean score
        self.t_len = np.diff(X.indptr).astype(np.float64)
        return self

    def _similarity_row(self, idx, val):
        """Similarity of one query (word ids idx, weights val) to every training row."""
        n = self.X.shape[0]
        if len(idx):
            starts, ends = self.ptr[idx], self.ptr[idx + 1]
            lens = ends - starts
            pos = np.repeat(starts - np.concatenate([[0], np.cumsum(lens)[:-1]]), lens) + np.arange(lens.sum())
            w = self.post_vals[pos] * np.repeat(np.asarray(val, dtype=np.float64), lens)
            dot = np.bincount(self.post_rows[pos], weights=w, minlength=n)
        else:
            dot = np.zeros(n)
        if self.metric == "euclid":
            return 2.0 * dot - self.t_len
        return dot

    def neighbours(self, Xq, k):
        """(sims, labels) of the k nearest training rows for every query row, best first."""
        if self.search == "dense":
            return self._neighbours_dense(Xq, k)
        nq, n = Xq.shape[0], self.X.shape[0]
        k_eff = min(k, n)
        best_s = np.full((nq, k), -np.inf, dtype=np.float64)
        best_y = np.zeros((nq, k), dtype=np.int64)
        for i in range(nq):
            sims = self._similarity_row(*Xq.row(i))
            top = np.argpartition(-sims, k_eff - 1)[:k_eff] if k_eff < n else np.arange(n)
            top = top[np.lexsort((top, -sims[top]))]  # best first; equal scores: lower row first
            best_s[i, :k_eff] = sims[top]
            best_y[i, :k_eff] = self.y[top]
        return best_s, best_y

    def _neighbours_dense(self, Xq, k):
        """Milestone 3 neighbour search (dense chunks), cosine only. Reference for tests."""
        if self.metric != "cosine":
            raise ValueError("dense search supports cosine only")
        nq = Xq.shape[0]
        best_s = np.full((nq, k), -np.inf, dtype=np.float32)
        best_y = np.zeros((nq, k), dtype=np.int64)
        for qs in range(0, nq, self.qb):
            qe = min(qs + self.qb, nq)
            Q = Xq.dense(qs, qe)
            bs, by = best_s[qs:qe], best_y[qs:qe]
            for ts in range(0, self.X.shape[0], self.tc):
                te = min(ts + self.tc, self.X.shape[0])
                S = Q @ self.X.dense(ts, te).T
                cat_s = np.concatenate([bs, S], axis=1)
                cat_y = np.concatenate([by, np.broadcast_to(self.y[ts:te], S.shape)], axis=1)
                top = np.argpartition(-cat_s, k - 1, axis=1)[:, :k]
                bs = np.take_along_axis(cat_s, top, 1)
                by = np.take_along_axis(cat_y, top, 1)
            order = np.argsort(-bs, axis=1)
            best_s[qs:qe] = np.take_along_axis(bs, order, 1)
            best_y[qs:qe] = np.take_along_axis(by, order, 1)
        return best_s, best_y

    def scores_from_neighbours(self, sims, labels, k=None):
        k = k or self.k
        sims, labels = sims[:, :k], labels[:, :k]
        valid = np.isfinite(sims)  # fewer training rows than k: unused slots are -inf
        w = np.maximum(sims, 0) if self.weighted else np.ones_like(sims)
        w = np.where(valid, w, 0.0)
        out = np.zeros((sims.shape[0], self.C))
        rows = np.repeat(np.arange(sims.shape[0]), k)
        np.add.at(out, (rows, labels.ravel()), w.ravel())
        return out

    def scores(self, X):
        s, l = self.neighbours(X, self.k)
        return self.scores_from_neighbours(s, l)

    def predict(self, X):
        return self.scores(X).argmax(1)


class DecisionTree:
    """
    CART decision tree, written from scratch, on binary word-presence features.

    Every inner node asks one question: "does the description contain word w?". The
    question chosen is the one that most lowers the Gini impurity of the chapters:
        Gini(node) = 1 - sum_c p_c^2
        split cost = (n_yes * Gini(yes) + n_no * Gini(no)) / n
    Minimising the split cost is the same as maximising
        sum_c yes_c^2 / n_yes + sum_c no_c^2 / n_no      (yes_c = rows of chapter c that have w)
    which is what the code computes for every candidate word at once.

    For speed, a node only looks at words that occur in its own rows (a word absent from
    every row cannot split them), and counts them with one np.bincount over the node's
    non-zero entries.

    Stopping: max_depth, at least min_leaf rows on each side, pure node, or no split that
    lowers the impurity. Every node stores its chapter counts, so the tree can be read at
    any smaller depth without retraining (predict(..., max_depth=d)); that is how the depth
    is tuned on validation from one tree.

    Scores: log of the Laplace-smoothed chapter shares in the leaf, log((count_c + 1) / (n + C)).
    They are log-probabilities, so the real chapter prior is added like for Naive Bayes.
    """

    def __init__(self, n_classes, max_depth=40, min_leaf=3):
        self.C, self.max_depth, self.min_leaf = n_classes, max_depth, min_leaf

    @staticmethod
    def _entries(X, rows):
        """Positions in X.indices/X.data of all non-zero entries of `rows`, and each entry's row."""
        starts = X.indptr[rows]
        lens = X.indptr[rows + 1] - starts
        total = int(lens.sum())
        pos = np.repeat(starts - np.concatenate([[0], np.cumsum(lens)[:-1]]), lens) + np.arange(total)
        return pos, np.repeat(rows, lens)

    def fit(self, X, y):
        y = np.asarray(y)
        C, ml = self.C, self.min_leaf
        self.feature, self.yes, self.no, self.depth, self.counts = [], [], [], [], []

        def new_node(counts, depth):
            self.feature.append(-1)
            self.yes.append(-1)
            self.no.append(-1)
            self.depth.append(depth)
            self.counts.append(counts)
            return len(self.feature) - 1

        root_rows = np.arange(X.shape[0])
        stack = [(new_node(np.bincount(y, minlength=C), 0), root_rows)]
        while stack:
            node, rows = stack.pop()
            counts, d, n = self.counts[node], self.depth[node], len(rows)
            if d >= self.max_depth or n < 2 * ml or counts.max() == n:
                continue  # leaf
            pos, ent_rows = self._entries(X, rows)
            if len(pos) == 0:
                continue
            feats = X.indices[pos]
            words, inv = np.unique(feats, return_inverse=True)
            yes = np.bincount(inv * C + y[ent_rows], minlength=len(words) * C).reshape(-1, C).astype(np.float64)
            n_yes = yes.sum(1)
            n_no = n - n_yes
            no = counts - yes
            ok = (n_yes >= ml) & (n_no >= ml)
            if not ok.any():
                continue
            with np.errstate(divide="ignore", invalid="ignore"):
                gain = (yes ** 2).sum(1) / n_yes + (no ** 2).sum(1) / n_no
            gain[~ok] = -np.inf
            b = int(gain.argmax())  # ties: the smallest word id, i.e. the most frequent word
            if gain[b] <= (counts.astype(np.float64) ** 2).sum() / n + 1e-9:
                continue  # no split lowers the impurity
            w = int(words[b])
            has = np.isin(rows, ent_rows[feats == w], assume_unique=False)
            r_yes, r_no = rows[has], rows[~has]
            self.feature[node] = w
            self.yes[node] = new_node(yes[b].astype(np.int64), d + 1)
            self.no[node] = new_node(no[b].astype(np.int64), d + 1)
            stack.append((self.no[node], r_no))
            stack.append((self.yes[node], r_yes))
        self.feature = np.array(self.feature)
        self.yes = np.array(self.yes)
        self.no = np.array(self.no)
        self.depth = np.array(self.depth)
        self.counts = np.array(self.counts, dtype=np.float64)
        self.log_share = np.log((self.counts + 1.0) / (self.counts.sum(1, keepdims=True) + self.C))
        return self

    def leaves(self, X, max_depth=None):
        """Node id where every row of X stops, reading the tree down to max_depth."""
        md = self.max_depth if max_depth is None else max_depth
        out = np.zeros(X.shape[0], dtype=np.int64)
        stack = [(0, np.arange(X.shape[0]))]
        while stack:
            node, rows = stack.pop()
            if len(rows) == 0:
                continue
            if self.feature[node] < 0 or self.depth[node] >= md:
                out[rows] = node
                continue
            pos, ent_rows = self._entries(X, rows)
            has = np.isin(rows, ent_rows[X.indices[pos] == self.feature[node]])
            stack.append((self.yes[node], rows[has]))
            stack.append((self.no[node], rows[~has]))
        return out

    def scores(self, X, max_depth=None):
        return self.log_share[self.leaves(X, max_depth)]

    def predict(self, X, max_depth=None):
        return self.scores(X, max_depth).argmax(1)

    def n_leaves(self, max_depth=None):
        md = self.max_depth if max_depth is None else max_depth
        return int(np.sum((self.feature < 0) & (self.depth <= md)) + np.sum((self.feature >= 0) & (self.depth == md)))

    def rules(self, vocab, chapters, max_depth=3, min_rows=1):
        """The top of the tree as readable if/else lines, e.g. to compare with HS chapter names."""
        words = {i: w for w, i in vocab.items()}
        lines = []

        def walk(node, indent):
            c = self.counts[node]
            n = int(c.sum())
            if n < min_rows:
                return
            top = int(c.argmax())
            summary = f"-> chapter {chapters[top]} ({c[top] / n:.0%} of {n:,} rows)"
            if self.feature[node] < 0 or self.depth[node] >= max_depth:
                lines.append("  " * indent + summary)
                return
            w = words[int(self.feature[node])]
            lines.append("  " * indent + f'if "{w}" in description:   [{summary[3:]}]')
            walk(self.yes[node], indent + 1)
            lines.append("  " * indent + "else:")
            walk(self.no[node], indent + 1)

        walk(0, 0)
        return lines
