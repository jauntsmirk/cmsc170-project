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


def top_k_rows(sims, k, rows=None):
    """
    Positions of the k largest similarities, best first. Equal similarities (common here:
    many descriptions are exact duplicates) are broken by the LOWER training row number, so
    the same neighbours come out every time and from both searches below. Similarities are
    compared after rounding to 9 decimals, so two ways of adding up the same dot product
    (which can differ in the last bits) still count as a tie.
    rows: training row number of each entry (default: its position).
    """
    sims = np.asarray(sims, dtype=np.float64)
    rows = np.arange(len(sims)) if rows is None else np.asarray(rows)
    r = np.round(sims, 9)
    k = min(k, len(r))
    if k < len(r):
        kth = -np.partition(-r, k - 1)[k - 1]
        cand = np.flatnonzero(r >= kth)  # everything that can make the top k, ties included
    else:
        cand = np.arange(len(r))
    order = cand[np.lexsort((rows[cand], -r[cand]))]
    return order[:k]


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
            top = top_k_rows(sims, k_eff)  # best first; equal scores: lower row first
            best_s[i, :k_eff] = sims[top]
            best_y[i, :k_eff] = self.y[top]
        return best_s, best_y

    def _neighbours_dense(self, Xq, k):
        """Milestone 3 neighbour search (dense chunks), cosine only. Reference for tests.
        Uses the same tie rule as neighbours() (top_k_rows), so both return the same rows."""
        if self.metric != "cosine":
            raise ValueError("dense search supports cosine only")
        nq, n = Xq.shape[0], self.X.shape[0]
        best_s = np.full((nq, k), -np.inf, dtype=np.float64)
        best_y = np.zeros((nq, k), dtype=np.int64)
        for qs in range(0, nq, self.qb):
            qe = min(qs + self.qb, nq)
            Q = Xq.dense(qs, qe).astype(np.float64)
            bs = np.full((qe - qs, 0), -np.inf)
            br = np.zeros((qe - qs, 0), dtype=np.int64)
            tc = min(self.tc, 4000)  # float64 chunks: 4,000 rows x 33k words is about 1 GB
            for ts in range(0, n, tc):
                te = min(ts + tc, n)
                S = Q @ self.X.dense(ts, te).astype(np.float64).T
                cat_s = np.concatenate([bs, S], axis=1)
                cat_r = np.concatenate([br, np.broadcast_to(np.arange(ts, te), S.shape)], axis=1)
                keep = [top_k_rows(cat_s[i], k, cat_r[i]) for i in range(qe - qs)]
                bs = np.array([cat_s[i, t] for i, t in enumerate(keep)])
                br = np.array([cat_r[i, t] for i, t in enumerate(keep)])
            kk = bs.shape[1]
            best_s[qs:qe, :kk] = bs
            best_y[qs:qe, :kk] = self.y[br]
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
