# Concepts

Discrete Fréchet distance compares two ordered point sequences while preserving their order. It can tolerate different rates of progression, unlike pointwise Euclidean distance, but it does not ignore arbitrary scaling or poor preprocessing.

`trajsearch` makes two explicit approximations:

1. The embedding is only a proxy for Fréchet similarity.
2. Only the retrieved candidate pool is evaluated exactly.

Consequently, a result is exact *within the candidate pool*, not necessarily globally exact. Use `evaluate_retrieval` on a validation subset to quantify the risk.

Univariate arrays use shape `(N, T)`; multivariate arrays use `(N, T, D)`. A query can use `(T,)` or `(T, D)`. Variable-length sequences are accepted as a sequence of arrays and resampled only for FAISS embedding; exact reranking uses their original lengths.
