Answers: `qwen3.5:4b`. Judge: `phi4-mini:latest`.

| Measure | Result | Rate | 95% interval |
|---|---|---|---|
| Answerable questions that got an answer | 27 of 30 | 90% | 74% to 97% |
| Answerable questions with the right facts | 27 of 30 | 90% | 74% to 97% |
| Answers citing a right page | 27 of 27 | 100% | 88% to 100% |
| Unanswerable questions that got "I don't know" | 10 of 10 | 100% | 72% to 100% |
| Sentences supported by their quote | 45 of 47 | 96% | 86% to 99% |

Median time 5.0 s. Mean tokens 1376 in, 112 out.
Claims removed because the quote was not found: 0.
Errors: 0.

## Problems

- Are companies listed on a stock exchange in another country exempt from ownership checks? Not supported: "Financial institutions cannot use a risk-based approach to collect beneficial ownership information from companies listed on foreign exchanges." Quote: "Financial institutions may not take a 'risk-based approach' to collecting the required beneficial ownership information from legal entity customers that are listed on foreign exchanges." (The quote states that financial institutions 'may not take a risk-based approach,' which implies that there is a possibility but not a certainty that they cannot use such an approach. The statement uses 'cannot,' which is a stronger term than 'may not.' Therefore, the quote does not fully support the statement because it does not confirm that financial institutions are absolutely prohibited from using a risk-based approach.)
- What is the credit limit for the point of sale exemption? Not supported: "The point of sale exception applies to accounts opened at the cash register or for use at the private label retailer only with a credit limit of up to $50,000." Quote: "up to a limit of $50,000." (The quote specifies an upper limit of $50,000 but does not mention the point of sale exception, the cash register, or the private label retailer. Therefore, the statement adds details not contained in the quote.)
- Which SAR field is 38(h)? Wrongly refused.
- What physical signs might a teller notice in a trafficking victim? Wrongly refused.
- How much foreign currency can Chinese citizens buy per year? Wrongly refused.
