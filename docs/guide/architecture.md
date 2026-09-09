# Architecture

```mermaid
flowchart LR
    A[Input ndarray or NPY] --> B[EmbeddingTransformer]
    B --> C[FAISS Index]
    D[Query] --> B2[Query embedding]
    B2 --> C
    C --> E[Candidate IDs]
    E --> F[Rolling-row DP]
    F --> G[SearchResults]
```

The API owns orchestration. The embedding transformer owns fixed-dimensional representations. The FAISS module owns retrieval. The `frechet` package owns mathematical distance implementations. Persistence writes those state boundaries as JSON, NPY/NPZ, and a native FAISS index file.
