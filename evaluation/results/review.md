# Checking the judge

Every sentence in `answers.json` was read against its quote, using the judge's own rule: the quote alone must
show that the whole sentence is true.

| | Supported sentences | Rate |
|---|---|---|
| Judge, `phi4-mini:latest` | 45 of 47 | 96% |
| Review | 41 of 47 | 87% |

## Sentences the review did not accept

| Question | Problem | Judge |
|---|---|---|
| What key term should a SAR about Chinese money laundering networks include? | Says the term is "required". The document says FinCEN "requests" it. **This changes the meaning.** | Missed |
| What is the credit limit for the point of sale exemption? | The quote has only the amount | Caught |
| How much money does human trafficking make each year? | The quote does not say what makes the money | Missed |
| What jobs do money mules claim to have when they open an account? | The quote lists jobs, but not whose they are | Missed |
| How much did Americans lose to digital asset investment scams in 2025? | The quote does not name the FBI as the source | Missed |
| Which region received the most money from cyber scam ACH transfers? | The quote has one region, so it does not show which is highest | Missed |

The judge also rejected one good sentence, about companies listed on foreign exchanges.

## What this shows
- Five of the six are true according to the page. Their quotes are too short to prove it. One is wrong.
- The judge agreed with 29 of 30 labelled test pairs, but caught only 1 of 6 real problems. The test pairs have
  obvious mistakes, such as a swapped number. Real ones are subtler.
- `qwen2.5-coder:7b` caught 4 of the 6, but also rejected 7 good sentences.
- Read the judge's score as an upper limit. A stronger judge and harder test pairs are the next improvement.

## Judge comparison on 30 labelled pairs

| Judge | Agrees with labels | Wrong pairs accepted | Right pairs rejected |
|---|---|---|---|
| `phi4-mini:latest` | 29 of 30 | 1 of 15 | 0 of 15 |
| `qwen2.5-coder:7b` | 27 of 30 | 0 of 15 | 3 of 15 |
| `granite4:3b` | 25 of 30 | 5 of 15 | 0 of 15 |
| `ministral-3:3b` | 24 of 30 | 0 of 15 | 6 of 15 |
