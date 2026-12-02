# Benchmark plan

Do not publish resume metrics until the benchmark runner has been executed and results are reproducible.

- **Recall@5:** labelled queries with a relevant chunk in the top five / total labelled queries.
- **Answer correctness:** manually review generated answers against expected answers and citation support.
- **Latency:** report warm and cold P50/P95 separately; split embedding, retrieval and generation.
- **Cost:** local inference has no per-token API charge; record model and hardware configuration.

A fixed labelled dataset and benchmark runner are the next evaluation milestone.
