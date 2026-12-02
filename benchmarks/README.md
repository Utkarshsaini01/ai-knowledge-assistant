# Benchmarks

All reported metrics must be reproducible from a committed script, dataset version and configuration.

Planned measurements:

- **Recall@5:** share of labelled queries whose relevant document/chunk appears in the top five retrieved results.
- **Answer correctness:** manually reviewed comparison against expected answers.
- **P50/P95 latency:** measured separately for retrieval and end-to-end query execution.
- **Token usage/cost:** recorded only for hosted inference providers that return usage metadata.

Do not add unmeasured performance claims to the README or resume.
