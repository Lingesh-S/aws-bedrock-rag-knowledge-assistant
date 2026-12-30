Embeddings: BAAI/bge-small-en-v1.5, reranker: Xenova/ms-marco-MiniLM-L-6-v2

## Questions (30)

| Mode | Hit@1 | Hit@5 | MRR@10 | Median time |
|---|---|---|---|---|
| vector | 73% | 100% | 0.83 | 33 ms |
| keyword | 73% | 93% | 0.80 | 0 ms |
| hybrid | 73% | 97% | 0.84 | 16 ms |
| reranked | 87% | 100% | 0.91 | 1338 ms |

Not in the top 5:
- keyword: How much did Americans lose to digital asset investment scams in 2025? (rank over 10)
- keyword: How do launderers move stolen crypto between blockchains? (rank 7)
- hybrid: How much did Americans lose to digital asset investment scams in 2025? (rank 9)

## Reference lookups (7)

| Mode | Hit@1 | Hit@5 | MRR@10 | Median time |
|---|---|---|---|---|
| vector | 14% | 29% | 0.23 | 48 ms |
| keyword | 100% | 100% | 1.00 | 0 ms |
| hybrid | 43% | 71% | 0.54 | 24 ms |
| reranked | 86% | 100% | 0.89 | 1451 ms |

Not in the top 5:
- vector: 31 CFR 1020.220 (rank over 10)
- vector: FIN-2025-A002 (rank over 10)
- vector: 31 CFR 1010.230(e)(2)(xv) (rank over 10)
- vector: section 6050I (rank over 10)
- vector: FIN-2018-G001 (rank 8)
- hybrid: 31 CFR 1010.230(e)(2)(xv) (rank 6)
- hybrid: section 6050I (rank 7)
