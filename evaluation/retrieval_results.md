Embeddings: BAAI/bge-small-en-v1.5, reranker: Xenova/ms-marco-MiniLM-L-6-v2

## Questions (25)

| Mode | Hit@1 | Hit@5 | MRR@10 | Median time |
|---|---|---|---|---|
| vector | 68% | 100% | 0.80 | 14 ms |
| keyword | 68% | 92% | 0.76 | 0 ms |
| hybrid | 68% | 96% | 0.81 | 11 ms |
| reranked | 84% | 100% | 0.90 | 839 ms |

Not in the top 5:
- keyword: How much did Americans lose to digital asset investment scams in 2025? (rank over 10)
- keyword: How do launderers move stolen crypto between blockchains? (rank 7)
- hybrid: How much did Americans lose to digital asset investment scams in 2025? (rank 9)

## Reference lookups (7)

| Mode | Hit@1 | Hit@5 | MRR@10 | Median time |
|---|---|---|---|---|
| vector | 14% | 29% | 0.23 | 25 ms |
| keyword | 100% | 100% | 1.00 | 0 ms |
| hybrid | 43% | 71% | 0.54 | 11 ms |
| reranked | 86% | 100% | 0.89 | 912 ms |

Not in the top 5:
- vector: 31 CFR 1020.220 (rank over 10)
- vector: FIN-2025-A002 (rank over 10)
- vector: 31 CFR 1010.230(e)(2)(xv) (rank over 10)
- vector: section 6050I (rank over 10)
- vector: FIN-2018-G001 (rank 8)
- hybrid: 31 CFR 1010.230(e)(2)(xv) (rank 6)
- hybrid: section 6050I (rank 7)
