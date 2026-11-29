# Classifying Philippine Import Goods into HS Chapters from Their Descriptions

**CMSC 170: Introduction to Artificial Intelligence, Team Kramer**
Mark Justin Feliciano, Ivan Joas Managat, Jose Anrhed Pesimo

[Repository](https://github.com/jauntsmirk/cmsc170-project) | Presentation slides: _link to be added_

> Draft status: sections marked **TO DO** wait for the Milestone 4 runs. Everything else uses the
> Milestone 3 results (five seeds). Remove this note before the final deadline.

## 1. Problem statement and motivation

Every shipment entering the Philippines is declared to the Bureau of Customs. Each declaration
describes the goods in free text, such as "PALM OLEIN IN BULK" or "CABLE 6M WITH WATERPROOF
CONNECTOR", and carries a Harmonized System (HS) tariff code that sets the duty rate. The same
product can be worded many ways, checking each description against its code by hand gets harder as
volume grows (about 1.2 million import rows in 2012 and 9.4 million in 2025), and a wrong code can
mean the wrong duty.

The task is multi-class text classification: given the goods description, predict the HS chapter,
the first two digits of the code (96 chapters). A good model could help brokers and customs staff
triage declarations and flag descriptions that do not match their code. We compare how well four
methods learn this, why some do better, and how each holds up on years it was not trained on.

## 2. Dataset

- **Source:** Philippine Bureau of Customs import transactions, 2012 to 2025, compiled by BetterGov.PH
  ([Hugging Face](https://huggingface.co/datasets/bettergovph/open-customs-data)).
- **Size:** 65,163,468 rows in 37 columns across 14 yearly files (205 MB to 1.8 GB each).
- **Features used:** the goods description text. The dutiable value (PHP) is used only to report the
  share of value on wrong predictions.
- **Target:** HS chapter, the first two digits of the 11-digit `hs_code`. The labels are what importers
  declared, so some label noise is expected (chapter 01 is mostly unrelated goods).
- **Sampling:** one streaming pass per yearly file with reservoir sampling (Algorithm R), fixed seed per
  year. Each year gives a natural sample of 5,000 rows and a balanced pool of up to 400 rows per
  chapter. Chapters are then capped (1,500 per chapter for training, 200 for validation and the
  balanced test), and rare chapters are kept whole and never copied.
  Full details: [SAMPLING.md](docs/SAMPLING.md).
- **Preprocessing:** remove shipment references and quantity notes, lowercase, tokenize, drop stopwords,
  pad 10-digit codes (leading zero lost from 2020) to 11 digits, fit the vocabulary and idf weights on
  training text only, and build count or tf-idf features in a hand-written sparse matrix.

| Split | Years | Rows | Purpose |
|---|---|---|---|
| Train | 2012 to 2021 | 143,051 | Learn the models |
| Validation | 2022 | 19,050 | Choose settings |
| Test, balanced | 2023 to 2025 | 19,200 | Every chapter counts equally (200 rows each) |
| Test, natural | 2023 to 2025 | 15,000 | Real chapter mix, like real traffic |

## 3. Methods

All four are implemented from scratch in `hsclf/models.py` and compared on the same data and protocol.

- **Naive Bayes with Laplace smoothing.** Counts words per chapter and picks the chapter that makes the
  words most likely. Smoothing keeps a word never seen in a chapter from zeroing the score.
- **Multi-class Perceptron.** One weight vector per chapter on tf-idf features. When the predicted
  chapter is wrong, the true chapter's weights go up and the predicted chapter's go down. Weights are
  averaged over updates for stability.
- **k-Nearest Neighbors.** Stores all training rows and lets the k most similar ones vote, using cosine
  similarity on length-normalized tf-idf vectors (the same neighbors as Euclidean distance on those
  vectors) with similarity-weighted votes. We also run the Lab 06 version promised in the proposal:
  Euclidean distance on binary word vectors with a plain majority vote (`knn_euclid`, a variant of
  k-NN, not a separate method). The neighbour search uses an inverted index (for each word, the
  training rows containing it), which gives the same neighbours as the full dot product while
  skipping the multiplications by zero.
- **Decision Tree (CART).** Each node asks "does the description contain word w?" and picks the word
  that most lowers the Gini impurity of the chapters, on binary word-presence features. Every node
  keeps its chapter counts, so one tree grown deep can be read at any depth; the depth is chosen on
  validation. At least 3 rows must stay on each side of a split. Its rules can be read directly
  (`results/tree_rules.txt`) and compared with how HS chapters are defined.

Extras tested: bigrams and larger vocabularies, number tokens such as `#v` for "220V", and real
chapter priors (a Bayes-rule correction after scoring, with its strength chosen on the 2022 natural
sample).

## 4. Experimental setup

- **Splits:** by year (table above), so the test measures years the model never saw.
- **Protocol:** vocabulary and idf fitted on training text only, settings chosen on the 2022 validation
  year, then refit on train plus validation and scored once on both test sets.
- **Metrics (own code, `hsclf/metrics.py`):** accuracy, macro-F1 (the fair summary over 96 uneven
  chapters), weighted F1, top-3 accuracy, per-chapter precision and recall, confusion matrix, and the
  share of dutiable value on wrong predictions.
- **Seeds:** five (170 to 174). The seed changes which rows survive the 1,500-per-chapter cap, so the
  spread shows sensitivity to the training sample. Gaps under about 1 point are treated as ties.
- **Hyperparameters:** Naive Bayes alpha {0.01, 0.1, 0.5, 1}, Perceptron epochs {2, 3, 5, 10}, k-NN k
  {1, 5, 15, 30, 50}, Decision Tree depth {25, 50, 100, 200, 400, 800, 1600}, vocabulary 2,000 to
  40,000 with and without bigrams (chosen per method on validation).
- **Real chapter prior strength:** chosen from {0, 0.25, 0.5, 1, 2, 4} on 2022 data. Milestone 3 used
  natural-2022 accuracy alone; the final rule uses the average of natural-2022 accuracy and
  balanced-2022 macro-F1, so the choice also sees the cost on rare chapters.
- **Baselines:** random guessing gives about 1%, always guessing the biggest chapter 16.1% on the
  natural test.

## 5. Results

Five seeds, vocabulary 40,000 with bigrams, mean over seeds (standard deviations in
[m3_comparison.md](results/m3_comparison.md)).

| Method | Prior | Balanced acc | Balanced macro-F1 | Natural acc | Natural macro-F1 | Natural top-3 |
|---|---|---|---|---|---|---|
| Perceptron | balanced | 0.7227 | 0.7219 | 0.5480 | 0.4813 | 0.7323 |
| Naive Bayes | balanced | 0.6991 | 0.7007 | 0.5500 | 0.4834 | 0.7502 |
| k-NN | balanced | 0.6514 | 0.6502 | 0.4504 | 0.3999 | 0.6327 |
| Perceptron | real | 0.6497 | 0.6792 | 0.6275 | 0.5951 | 0.8245 |
| Naive Bayes | real | 0.6448 | 0.6729 | 0.6210 | 0.5876 | 0.8266 |

**TO DO (after running `scripts/run_m4.ps1`):** replace this table with the final one from
`results/m3_comparison.md` (it then includes the Decision Tree, the Lab 06 k-NN and the combined
prior rule), and add the learning curve (`fig7_learning_curve.png`), the chapter 01 result
(`fig8_exclude_ch01.png`) and a few rules from `results/tree_rules.txt`.

![Three methods, balanced prior](results/figures/fig1_methods.png)
![Effect of the real prior](results/figures/fig2_prior.png)
![Validation macro-F1 against vocabulary size](results/figures/fig3_sweep.png)
![Recall by chapter size](results/figures/fig4_per_chapter.png)
![Perceptron training errors](results/figures/fig5_perceptron.png)
![Natural against balanced trade-off](results/figures/fig6_tradeoff.png)
![Learning curve](results/figures/fig7_learning_curve.png)
![Chapter 01 excluded](results/figures/fig8_exclude_ch01.png)

## 6. Discussion

These are our readings of the results, not tested causes, unless stated.

- **Perceptron vs Naive Bayes.** The Perceptron leads by 2.4 points on the balanced test, far above the
  seed spread (about 0.2 points). On the natural test they tie, and Naive Bayes is clearly better on
  top-3. The Perceptron learns weights that separate similar chapters when classes are equally common,
  while Naive Bayes gives better-calibrated scores.
- **k-NN is last and least stable.** It is 6 to 10 points behind, its spread is 5 to 10 times larger,
  and its best k changes with the seed. Short generic descriptions such as "SPARE PARTS" have
  near-identical neighbors in several chapters.
- **Vocabulary and bigrams.** The full vocabulary added 3.5 to 4.5 points over the first run. Bigrams
  only help once the vocabulary is large enough (about 1 point at 40,000).
- **Number tokens** gave no consistent gain on the validation sweep.
- **Real prior.** Natural accuracy rises about 7 to 8 points and natural macro-F1 about 10 to 11, the
  value on wrong rows falls about 6 points, and chapter-01 predictions drop sharply (273 to 6 for Naive
  Bayes). The price is 5 to 7 points of balanced accuracy, because the prior favors common chapters.
  Which setting is better depends on the use, and the natural test matches real traffic.
- **Where the models fail.** Chapters 39, 73, 84, 85 and 90 have the lowest recall. Chapters 84 and 85
  are confused with each other and with 87 and 90, and short part descriptions fit several of them.
- **Limitations.** Label noise in the source (chapter 01), a balanced training set that differs from real
  traffic, equal sampling per year rather than proportional to volume, thin chapters in the natural
  test, and the prior strength depending on how it is chosen. **TO DO:** add the Milestone 4
  findings: how the Decision Tree and Lab 06 k-NN compare and why, what the learning curve says about
  sample size, what removing chapter 01 changes, and whether the combined rule picks steadier strengths.
- **Possible improvements.** Character n-grams for misspellings and abbreviations, more training rows
  if the learning curve is still rising, a pruned or depth-limited tree per chapter group, and
  predicting the 4-digit heading after the chapter.

## 7. Conclusion

**TO DO:** write after the Milestone 4 runs. Draft: with balanced training the Perceptron is best on
the balanced test and ties Naive Bayes on the natural test, k-NN is last, and a real chapter prior moves
the models toward real traffic at a cost on the balanced test.

## 8. References

- Bureau of Customs of the Philippines. (2012 to 2025). Import Transaction Records. Compiled by
  BetterGov.PH. https://huggingface.co/datasets/bettergovph/open-customs-data
- Abante, K. (2020). An Open Data Set of Twenty Million Import Transactions from the Bureau of Customs
  of the Philippines (2012-2019). doi:10.13140/RG.2.2.24053.73444
- World Customs Organization. What is the Harmonized System (HS)? wcoomd.org
- Vitter, J. S. (1985). Random sampling with a reservoir. ACM Transactions on Mathematical Software.
  (Algorithm R, used for sampling.) **TO DO:** confirm this citation before submitting.
- Course materials: CMSC 170 labs on bag-of-words, Naive Bayes, k-NN and the Perceptron.

### AI tool disclosure

**TO DO:** the group must confirm and edit this paragraph so it is true and complete.

We used Claude (Anthropic) during the project. It searched and compared candidate datasets and helped
draft the Milestone 1 proposal. It explained and reviewed our code and suggested improvements. It also
wrote code that the group reviewed, tested and can explain: the real chapter priors and number tokens
(`adjust_for_prior`, `prior_log_ratio` in `hsclf/models.py`, the numbers option in `hsclf/text.py`, the
matching changes in `hsclf/experiment.py` and `scripts/run_seeds.py`) and their tests
(`tests/test_priors_numbers.py`); the Milestone 4 code (the inverted-index k-NN search and the
Euclidean option in `KNN`, the `DecisionTree` class, the combined prior rule, the new options in
`run_seeds.py`, `summarize_seeds.py` and `plot_results.py`, `scripts/show_tree_rules.py`,
`scripts/run_m4.ps1`, `tests/test_m4.py`); and first drafts of the README, this page and the
Milestone 4 report. **TO DO:** list anything else written or edited with AI help.

## 9. Links

- Repository: https://github.com/jauntsmirk/cmsc170-project
- Presentation slides: _link to be added_
- Task log: [TASK_LOG.md](docs/TASK_LOG.md)
