# Results over seeds

Mean ± sample standard deviation (ddof=1) over the seeds listed. The seed changes which training rows survive the per-chapter cap; the test sets are the same for every seed.

## Balanced test (2023-2025, 200 rows per chapter)

| Method | Vocab | Bigrams | Numbers | Prior | Excluded | Train frac | Seeds | Accuracy | Macro-F1 | Top-3 acc. | Value on wrong rows | Predicted as ch. 01 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| knn | 40000 | yes | no | balanced | - | 1.0 | 5 | 0.6514 ± 0.0094 | 0.6502 ± 0.0091 | 0.7775 ± 0.0227 | 8.3% ± 0.5 | 310 ± 72 |
| knn | 40000 | yes | no | balanced | 01 | 1.0 | 3 | 0.6607 ± 0.0063 | 0.6580 ± 0.0060 | 0.7952 ± 0.0105 | 8.8% ± 0.3 | 0 ± 0 |
| naive_bayes | 40000 | yes | no | balanced | - | 0.1 | 3 | 0.6468 ± 0.0063 | 0.6456 ± 0.0093 | 0.7802 ± 0.0028 | 10.1% ± 1.4 | 184 ± 121 |
| naive_bayes | 40000 | yes | no | balanced | - | 0.25 | 3 | 0.6683 ± 0.0017 | 0.6689 ± 0.0019 | 0.7983 ± 0.0010 | 8.3% ± 0.6 | 140 ± 6 |
| naive_bayes | 40000 | yes | no | balanced | - | 0.5 | 3 | 0.6824 ± 0.0028 | 0.6820 ± 0.0053 | 0.8138 ± 0.0029 | 8.0% ± 0.5 | 116 ± 13 |
| naive_bayes | 40000 | yes | no | balanced | - | 1.0 | 5 | 0.6991 ± 0.0011 | 0.7007 ± 0.0013 | 0.8290 ± 0.0006 | 7.1% ± 0.4 | 213 ± 9 |
| naive_bayes | 40000 | yes | no | balanced | 01 | 1.0 | 3 | 0.7043 ± 0.0016 | 0.7053 ± 0.0018 | 0.8332 ± 0.0008 | 7.1% ± 0.4 | 0 ± 0 |
| naive_bayes | 40000 | yes | no | real (strength 1, 2) | - | 1.0 | 5 | 0.6448 ± 0.0304 | 0.6729 ± 0.0195 | 0.7773 ± 0.0280 | 13.5% ± 11.1 | 42 ± 8 |
| naive_bayes | 40000 | yes | no | real_guarded (strength 1) | - | 1.0 | 5 | 0.6585 ± 0.0016 | 0.6818 ± 0.0014 | 0.7900 ± 0.0016 | 8.5% ± 0.3 | 45 ± 2 |
| perceptron | 40000 | yes | no | balanced | - | 0.1 | 3 | 0.6711 ± 0.0024 | 0.6706 ± 0.0023 | 0.7924 ± 0.0007 | 7.5% ± 3.5 | 152 ± 3 |
| perceptron | 40000 | yes | no | balanced | - | 0.25 | 3 | 0.6894 ± 0.0020 | 0.6887 ± 0.0011 | 0.8086 ± 0.0027 | 8.4% ± 0.8 | 146 ± 8 |
| perceptron | 40000 | yes | no | balanced | - | 0.5 | 3 | 0.7053 ± 0.0012 | 0.7041 ± 0.0010 | 0.8250 ± 0.0012 | 7.8% ± 0.7 | 140 ± 6 |
| perceptron | 40000 | yes | no | balanced | - | 1.0 | 5 | 0.7227 ± 0.0016 | 0.7219 ± 0.0019 | 0.8408 ± 0.0022 | 7.0% ± 0.4 | 146 ± 10 |
| perceptron | 40000 | yes | no | balanced | 01 | 1.0 | 3 | 0.7259 ± 0.0033 | 0.7257 ± 0.0029 | 0.8438 ± 0.0019 | 7.2% ± 0.7 | 0 ± 0 |
| perceptron | 40000 | yes | no | real (strength 0.25, 0.5) | - | 1.0 | 5 | 0.6497 ± 0.0566 | 0.6792 ± 0.0415 | 0.7765 ± 0.0474 | 18.3% ± 16.5 | 40 ± 21 |
| perceptron | 40000 | yes | no | real_guarded (strength 0.25) | - | 1.0 | 5 | 0.6768 ± 0.0065 | 0.6990 ± 0.0042 | 0.7987 ± 0.0053 | 11.0% ± 1.4 | 48 ± 5 |

## Natural test (2023-2025, real chapter mix)

| Method | Vocab | Bigrams | Numbers | Prior | Excluded | Train frac | Seeds | Accuracy | Macro-F1 | Top-3 acc. | Value on wrong rows | Predicted as ch. 01 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| knn | 40000 | yes | no | balanced | - | 1.0 | 5 | 0.4504 ± 0.0231 | 0.3999 ± 0.0134 | 0.6327 ± 0.0443 | 39.2% ± 5.3 | 481 ± 180 |
| knn | 40000 | yes | no | balanced | 01 | 1.0 | 3 | 0.4691 ± 0.0054 | 0.4060 ± 0.0081 | 0.6665 ± 0.0217 | 34.2% ± 1.8 | 0 ± 0 |
| naive_bayes | 40000 | yes | no | balanced | - | 0.1 | 3 | 0.4655 ± 0.0019 | 0.4024 ± 0.0143 | 0.6606 ± 0.0002 | 39.5% ± 3.0 | 314 ± 184 |
| naive_bayes | 40000 | yes | no | balanced | - | 0.25 | 3 | 0.4956 ± 0.0026 | 0.4328 ± 0.0038 | 0.6946 ± 0.0018 | 34.3% ± 0.8 | 221 ± 13 |
| naive_bayes | 40000 | yes | no | balanced | - | 0.5 | 3 | 0.5214 ± 0.0006 | 0.4507 ± 0.0145 | 0.7218 ± 0.0027 | 30.8% ± 1.8 | 187 ± 37 |
| naive_bayes | 40000 | yes | no | balanced | - | 1.0 | 5 | 0.5500 ± 0.0031 | 0.4834 ± 0.0010 | 0.7502 ± 0.0005 | 26.7% ± 0.6 | 273 ± 7 |
| naive_bayes | 40000 | yes | no | balanced | 01 | 1.0 | 3 | 0.5536 ± 0.0037 | 0.4839 ± 0.0013 | 0.7547 ± 0.0008 | 25.7% ± 0.6 | 0 ± 0 |
| naive_bayes | 40000 | yes | no | real (strength 1, 2) | - | 1.0 | 5 | 0.6210 ± 0.0018 | 0.5876 ± 0.0098 | 0.8266 ± 0.0026 | 20.2% ± 0.8 | 6 ± 4 |
| naive_bayes | 40000 | yes | no | real_guarded (strength 1) | - | 1.0 | 5 | 0.6218 ± 0.0018 | 0.5841 ± 0.0023 | 0.8257 ± 0.0029 | 20.4% ± 0.7 | 9 ± 3 |
| perceptron | 40000 | yes | no | balanced | - | 0.1 | 3 | 0.4739 ± 0.0014 | 0.4256 ± 0.0027 | 0.6459 ± 0.0057 | 35.5% ± 2.6 | 313 ± 48 |
| perceptron | 40000 | yes | no | balanced | - | 0.25 | 3 | 0.4993 ± 0.0019 | 0.4448 ± 0.0043 | 0.6784 ± 0.0053 | 31.0% ± 1.6 | 270 ± 20 |
| perceptron | 40000 | yes | no | balanced | - | 0.5 | 3 | 0.5231 ± 0.0065 | 0.4612 ± 0.0017 | 0.7049 ± 0.0100 | 29.4% ± 0.0 | 244 ± 31 |
| perceptron | 40000 | yes | no | balanced | - | 1.0 | 5 | 0.5480 ± 0.0030 | 0.4813 ± 0.0030 | 0.7323 ± 0.0025 | 26.8% ± 1.4 | 225 ± 11 |
| perceptron | 40000 | yes | no | balanced | 01 | 1.0 | 3 | 0.5537 ± 0.0012 | 0.4861 ± 0.0036 | 0.7380 ± 0.0017 | 26.1% ± 0.6 | 0 ± 0 |
| perceptron | 40000 | yes | no | real (strength 0.25, 0.5) | - | 1.0 | 5 | 0.6275 ± 0.0042 | 0.5951 ± 0.0111 | 0.8245 ± 0.0029 | 20.5% ± 1.0 | 4 ± 2 |
| perceptron | 40000 | yes | no | real_guarded (strength 0.25) | - | 1.0 | 5 | 0.6287 ± 0.0026 | 0.6001 ± 0.0046 | 0.8238 ± 0.0034 | 20.4% ± 0.8 | 4 ± 1 |

## Feature sweep (validation macro-F1, seed 170)

| Vocab | Bigrams | Numbers | knn | naive_bayes | perceptron |
|---|---|---|---|---|---|
| 2000 | no | no | 0.5745 (best 30) | 0.6112 (best 0.5) | 0.6267 (best 10) |
| 2000 | yes | no | 0.5490 (best 5) | 0.5910 (best 0.1) | 0.6148 (best 5) |
| 5000 | no | no | 0.6256 (best 30) | 0.6616 (best 0.5) | 0.6825 (best 3) |
| 5000 | yes | no | 0.5912 (best 50) | 0.6390 (best 0.5) | 0.6643 (best 5) |
| 10000 | no | no | 0.6387 (best 5) | 0.6839 (best 0.5) | 0.7006 (best 5) |
| 10000 | yes | no | 0.6241 (best 50) | 0.6661 (best 0.5) | 0.6911 (best 5) |
| 20000 | no | no | 0.6415 (best 15) | 0.6875 (best 0.1) | 0.7068 (best 5) |
| 20000 | yes | no | 0.6412 (best 15) | 0.6867 (best 0.1) | 0.7084 (best 5) |
| 40000 | no | no | 0.6415 (best 15) | 0.6875 (best 0.1) | 0.7068 (best 5) |
| 40000 | yes | no | 0.6536 (best 15) | 0.6957 (best 0.1) | 0.7157 (best 5) |
| 20000 | no | yes |  | 0.6846 (best 0.1) | 0.7057 (best 3) |
| 20000 | yes | yes |  | 0.6772 (best 0.1) | 0.7075 (best 5) |
| 40000 | no | yes |  | 0.6846 (best 0.1) | 0.7057 (best 3) |
| 40000 | yes | yes |  | 0.6898 (best 0.1) | 0.7183 (best 3) |
