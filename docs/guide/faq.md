# FAQ

## Does FAISS compute Fréchet distance?

No. FAISS retrieves candidates under the selected fixed-dimensional embedding and L2 metric. Exact discrete Fréchet distance is calculated afterward.

## Are the returned neighbors globally exact?

Only when the candidate pool contains the true neighbors. Use a flat embedding search with a candidate pool equal to the database for a very expensive global check, or quantify candidate recall with `evaluate_retrieval`.

## Why are distances different between methods?

They should agree within floating-point tolerance. If they do not, test the NumPy reference and report the trajectory shape, dtype, backend, and versions.
