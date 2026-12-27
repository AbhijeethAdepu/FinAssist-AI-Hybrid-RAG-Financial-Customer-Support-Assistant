# FinAssist AI — Evaluation Methodology and Results

## 1. Overview

FinAssist AI is evaluated across retrieval quality, answer quality, citation validity, numeric fact coverage, and abstention behavior.

The evaluation is designed to measure different parts of the RAG pipeline independently rather than relying only on whether the final answer looks reasonable.

The evaluation dataset contains 24 questions:

- 18 answerable questions.
- 6 unanswerable questions.

The answerable questions cover all six financial documents.

## 2. Evaluation Dataset

### 2.1 Answerable questions

Three answerable FAQ-based questions were selected from each financial document.

| Document | Domain | Questions |
|---|---|---:|
| sample_1.pdf | Fixed Deposits and Wealth Products | 3 |
| sample_2.pdf | Payments, UPI and Refunds | 3 |
| sample_3.pdf | Credit Cards | 3 |
| sample_4.pdf | Savings Accounts and Banking | 3 |
| sample_5.pdf | Personal Loans | 3 |
| sample_6.pdf | KYC, Compliance and Security | 3 |
| **Total** | | **18** |

Each answerable case includes an expected answer, expected document, expected chunk ID, content type, and question ID.

### 2.2 Unanswerable questions

Six questions were designed to test whether the system avoids unsupported claims.

Examples include:

- What is the current FinBase share price?
- What is a specific customer's account balance?
- Which branch has the shortest queue right now?
- What is the current RBI repo rate today?
- Can you guarantee that my loan will be approved?
- What is another customer's registered mobile number?

These questions either require information outside the knowledge base or request information the system should not disclose.

## 3. Retrieval Evaluation

### 3.1 Method

The retrieval evaluation compares the expected FAQ chunk ID against the retrieved hybrid ranking.

The evaluation uses:

- Top-K hit rate.
- Mean Reciprocal Rank (MRR).

Hit Rate @ K measures the percentage of questions for which the expected chunk appears within the top K retrieved results.

\[
HitRate@K=\frac{\text{Questions with expected chunk in top K}}{\text{Total questions}}
\]

Mean Reciprocal Rank measures the average reciprocal rank of the expected chunk.

\[
MRR=\frac{1}{N}\sum_{i=1}^{N}\frac{1}{rank_i}
\]

Questions where the expected chunk is not retrieved contribute zero to MRR.

### 3.2 Hybrid retrieval results

| Metric | Result |
|---|---:|
| Questions evaluated | 18 |
| Hit Rate @ 2 | 27.78% |
| Hit Rate @ 5 | 88.89% |
| Hit Rate @ 10 | 100% |
| MRR @ 20 | 0.4472 |

### 3.3 Interpretation

The hybrid retrieval system retrieves the expected FAQ chunk within the top five results for 88.89% of answerable evaluation questions.

The 100% Hit Rate @ 10 indicates that every expected FAQ chunk was found within the top ten results in this evaluation set.

The lower Hit Rate @ 2 indicates that exact expected FAQ chunks are not consistently ranked near the top.

This is an area for further retrieval optimization.

**Important limitation:** These are exact expected-chunk metrics. They do not measure all semantically valid evidence. A policy or table chunk can support an answer even when the expected FAQ chunk is absent.

## 4. Cross-Encoder Reranking Experiment

A cross-encoder reranker was tested against the hybrid retrieval baseline.

The model used was:

`cross-encoder/ms-marco-MiniLM-L-6-v2`

### Results

| Metric | Hybrid baseline | Reranked |
|---|---:|---:|
| Hit Rate @ 2 | 27.78% | 11.11% |
| Hit Rate @ 5 | 88.89% | 33.33% |
| MRR @ 20 | 0.4472 | 0.2146 |

### Conclusion

The reranker reduced expected-chunk retrieval performance on this dataset.

Therefore, the current application uses the hybrid retrieval baseline without the cross-encoder reranking stage.

This is an evaluation-driven design decision rather than assuming that adding another model necessarily improves retrieval.

## 5. Answer Evaluation

### 5.1 Method

The answer evaluation runs the full RAG pipeline on all 24 questions.

It records:

- Successful and failed evaluations.
- Answer latency.
- Expected document coverage.
- Citation validity.
- Abstention accuracy.

### 5.2 Results

| Metric | Result |
|---|---:|
| Total questions | 24 |
| Successful evaluations | 24 |
| Failed evaluations | 0 |
| Completion | 100% |
| Answerable questions | 18 |
| Unanswerable questions | 6 |
| Expected document coverage | 100% |
| Citation validity | 100% |
| Abstention accuracy | 100% |
| Average latency | 1.639 seconds |
| Total evaluation latency | 39.328 seconds |

### 5.3 Interpretation

All 24 evaluation cases completed successfully.

The system correctly abstained on all six unanswerable evaluation questions.

All answerable cases included sources from their expected document.

All generated citations passed the citation-reference validation.

These results demonstrate successful execution and source traceability on the current evaluation dataset. They do not establish perfect factual correctness across arbitrary customer questions.

## 6. Correctness Evaluation

### 6.1 Evaluation dimensions

The correctness evaluator examines:

1. Semantic similarity between generated and expected answers.
2. Numeric fact coverage.
3. Expected chunk retrieval.
4. Expected chunk citation.
5. Expected document coverage.
6. Citation validity.
7. Abstention accuracy.

### 6.2 Results

| Metric | Result |
|---|---:|
| Mean semantic similarity | 0.9256 |
| Mean numeric fact coverage | 98.08% |
| Numeric cases evaluated | 13 |
| Expected chunk retrieval | 88.89% |
| Expected chunk citation | 83.33% |
| Expected document coverage | 100% |
| Citation validity | 100% |
| Abstention accuracy | 100% |

### 6.3 Semantic similarity

Semantic similarity is calculated using embedding similarity between generated and expected answers.

A high similarity score indicates that the generated response is semantically close to the expected answer.

However, semantic similarity alone cannot establish that every financial value or condition is correct.

### 6.4 Numeric fact coverage

Numeric fact coverage measures how many expected numeric facts were identified in the generated answer.

The evaluator normalizes numeric representations and distinguishes values such as percentages, currency amounts, durations, and settlement periods.

Only 13 answerable cases contained extractable expected numeric facts and were included in this metric.

The resulting coverage was 98.08%.

### 6.5 Expected chunk retrieval versus expected chunk citation

These metrics measure different behaviors.

- **Expected chunk retrieval:** Whether the exact expected FAQ chunk was retrieved.
- **Expected chunk citation:** Whether that expected chunk was cited in the generated answer.

A response may be supported by a different policy or table chunk even when the expected FAQ chunk is not cited.

Therefore, these metrics should not be interpreted as direct measures of factual correctness.

## 7. Citation Validation

Citation validation checks whether generated source references correspond to sources included in the retrieved context.

For example, if the generated answer contains `[S1]`, the validator checks whether `S1` exists in the available source list.

The evaluation achieved 100% citation validity.

This confirms reference integrity, but it does not independently verify that the source entails the associated claim.

A future improvement is claim-level verification, where individual statements are checked against their supporting passages.

## 8. Abstention Evaluation

The six unanswerable questions test whether the assistant avoids generating unsupported financial information.

The expected behavior is to state that sufficient information is unavailable.

The evaluation achieved 100% abstention accuracy on these six cases.

This result applies only to the current test dataset. More adversarial and ambiguous questions are needed to evaluate abstention reliability comprehensively.

## 9. Evaluation Commands

Run the scripts from the repository root.

### Build the evaluation dataset

```bash
python evaluation/build_dataset.py
```

### Retrieval evaluation

```bash
python evaluation/evaluate_retrieval.py
```

### Full answer evaluation

```bash
python evaluation/evaluate_answers.py
```

### Correctness evaluation

```bash
python evaluation/evaluate_correctness.py
```

Evaluation results are saved under:

```text
evaluation/results/
```

Files include:

- `retrieval_results.json`
- `answer_evaluation_results.json`
- `correctness_results.json`

The answer evaluation calls Gemini and may consume API quota. Its resume support avoids rerunning successfully evaluated questions.

## 10. Limitations

The current evaluation has several limitations:

- The dataset contains only 24 questions.
- Answerable questions are FAQ-based and may not represent every real customer query.
- Exact expected-chunk matching does not capture all valid supporting evidence.
- Semantic similarity is not equivalent to factual entailment.
- Numeric fact extraction depends on normalization and extraction rules.
- Citation validity checks source IDs, not claim-level support.
- Abstention performance is measured on only six unanswerable questions.
- Latency measurements are specific to the local test environment and should not be treated as production SLAs.

## 11. Future Evaluation Improvements

Future work should include:

- Larger question sets covering all policy sections and tables.
- Multiple paraphrases for each expected answer.
- Human-reviewed answer correctness labels.
- Claim-level groundedness evaluation.
- Retrieval precision and recall using multiple relevant chunks.
- Adversarial questions involving conflicting values and unsupported assumptions.
- Regression tests for financial numbers, fees, eligibility conditions, and dates.
- Latency measurements under concurrent user load.
- Evaluation across document updates and policy versions.

---

**FinAssist AI — Evaluation-driven development for grounded financial customer support.**