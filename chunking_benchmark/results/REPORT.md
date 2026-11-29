# Chunking strategy benchmark: results

Generated from the benchmark run of 2026-11-28 (embedder: onnx-minilm (chroma)). 5 documents, 168 questions, 22 chunking strategies. Only the chunker changes between runs; the retriever (MiniLM + BM25, reciprocal rank fusion, top 5) and the answer model are fixed.

## Headline

- Best evidence recall@5: **fixed_1000_o200** (1000 chars, 200 overlap) with **89%** (95% CI 85% to 94%), MRR 0.76, 964 context tokens per question.
- Current app setting (recursive_1000_per_page): 83% recall@5, MRR 0.74, 742 context tokens.
- Best at an equal 1,200-token budget: **section** (91%).

## Documents

| Document | Type | Pages | Characters | Table rows found | Questions |
| --- | --- | --- | --- | --- | --- |
| Retrieval-Augmented Generation for Large Language Models: A Survey | Research paper (two columns, tables) | 21 | 109,831 | 140 | 36 |
| Trace-based Just-in-Time Type Specialization for Dynamic Languages (PLDI 2009) | Research paper (two columns, tables) | 14 | 82,726 | 18 | 33 |
| FIA Formula 1 Power Unit Financial Regulations, Issue 1 (16 August 2022) | Long manual / regulations (deep headings) | 62 | 150,489 | 71 | 33 |
| Uber Technologies Form 10-Q, quarter ended 31 March 2022 | Table-heavy financial report | 106 | 445,125 | 115 | 33 |
| Understanding Climate Change | Loosely structured prose | 33 | 71,952 | 0 | 33 |

Sources: [rag_survey](https://arxiv.org/abs/2312.10997); [tracemonkey_paper](https://raw.githubusercontent.com/mozilla/pdf.js/master/web/compressed.tracemonkey-pldi-09.pdf); [f1_financial_regulations](https://raw.githubusercontent.com/openai/openai-cookbook/main/examples/data/fia_f1_power_unit_financial_regulations_issue_1_-_2022-08-16.pdf); [uber_10q_q1_2022](https://raw.githubusercontent.com/run-llama/llama_index/main/docs/examples/data/10q/uber_10q_march_2022.pdf); [climate_change_notes](https://raw.githubusercontent.com/NirDiamant/RAG_Techniques/main/data/Understanding_Climate_Change.pdf)

## Question set

| Document | comparison | factual | false_premise | multi_hop | paraphrased | table | unanswerable |
| --- | --- | --- | --- | --- | --- | --- | --- |
| climate_change_notes | 1 | 27 | 0 | 2 | 1 | 0 | 2 |
| f1_financial_regulations | 0 | 25 | 0 | 1 | 2 | 3 | 2 |
| rag_survey | 3 | 20 | 1 | 1 | 4 | 4 | 3 |
| tracemonkey_paper | 0 | 23 | 0 | 2 | 2 | 4 | 2 |
| uber_10q_q1_2022 | 0 | 17 | 0 | 2 | 1 | 11 | 2 |

Every evidence phrase was checked to occur verbatim on its gold pages (`python -m chunking_benchmark.validate`). Unanswerable questions have no evidence and are scored only in the answer step.

## Overall results (experiment A, all documents)

| Strategy | Family | Settings | Hit@5 | MRR | Recall@5 | Recall @1200 tok | Page recall@5 | Precision@5 | Evidence intact | Context tokens | Chunks | % > 256 tok | Indexed tokens |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fixed_1000_o200 | Fixed size | 1000 chars, 200 overlap | 91% | 0.76 | 89% | 89% | 87% | 25% | 100% | 964 | 1,422 | 8% | 240,661 |
| small_to_big | Hierarchical | search 256-char children, return 1500-char parent | 90% | 0.75 | 87% | 86% | 87% | 23% | 100% | 1,285 | 5,041 | 0% | 195,314 |
| semantic_p95 | Semantic | break at top 5% sentence distances | 88% | 0.73 | 86% | 81% | 86% | 22% | 100% | 1,297 | 1,014 | 40% | 195,314 |
| section | Structure aware | split at headings, recursive 1000 inside | 89% | 0.76 | 86% | 91% | 85% | 22% | 100% | 684 | 1,725 | 6% | 206,464 |
| token_256 | Token | 256 tokens, 32 overlap | 87% | 0.74 | 85% | 85% | 85% | 24% | 100% | 1,200 | 1,135 | 3% | 220,467 |
| sentence_6 | Sentence | 6 sentences, 1 overlap | 88% | 0.74 | 85% | 88% | 85% | 25% | 100% | 706 | 1,712 | 5% | 231,671 |
| paragraph | Structure aware | PDF blocks merged to ~800 chars | 87% | 0.72 | 85% | 88% | 86% | 23% | 100% | 640 | 1,616 | 4% | 197,461 |
| semantic_p90 | Semantic | break at top 10% sentence distances | 87% | 0.71 | 85% | 84% | 83% | 22% | 100% | 1,159 | 1,140 | 32% | 195,314 |
| recursive_1000_per_page | Recursive | 1000/180 split page by page (current app) | 85% | 0.74 | 83% | 87% | 84% | 22% | 100% | 742 | 1,611 | 6% | 206,959 |
| recursive_1000 | Recursive | 1000 chars, 180 overlap | 85% | 0.74 | 83% | 86% | 83% | 22% | 100% | 774 | 1,549 | 6% | 209,504 |
| sentence_3 | Sentence | 3 sentences, 1 overlap | 86% | 0.74 | 82% | 86% | 87% | 29% | 100% | 379 | 3,760 | 1% | 283,317 |
| token_128 | Token | 128 tokens, 16 overlap | 86% | 0.73 | 81% | 84% | 87% | 23% | 100% | 616 | 1,921 | 1% | 220,473 |
| fixed_1000 | Fixed size | 1000 chars, no overlap | 82% | 0.65 | 80% | 81% | 83% | 22% | 97% | 955 | 1,206 | 8% | 196,443 |
| recursive_512_headers | Structure aware | recursive 512 + document/section header | 85% | 0.73 | 80% | 90% | 84% | 23% | 100% | 398 | 2,789 | 1% | 269,199 |
| page | Page | one chunk per PDF page | 80% | 0.68 | 79% | 64% | 74% | 20% | 100% | 3,408 | 580 | 52% | 195,314 |
| sentence_window | Hierarchical | search 1 sentence, return +/-2 sentences | 83% | 0.73 | 79% | 83% | 86% | 34% | 100% | 593 | 7,180 | 0% | 195,314 |
| fixed_512_o100 | Fixed size | 512 chars, 100 overlap | 83% | 0.67 | 79% | 82% | 87% | 23% | 100% | 508 | 2,434 | 1% | 240,949 |
| recursive_512 | Recursive | 512 chars, 100 overlap | 83% | 0.70 | 78% | 85% | 87% | 22% | 100% | 397 | 2,789 | 1% | 212,963 |
| sliding_512_s128 | Sliding window | 512-char window, 128 step | 80% | 0.73 | 78% | 85% | 81% | 48% | 100% | 516 | 7,067 | 1% | 732,375 |
| fixed_512 | Fixed size | 512 chars, no overlap | 78% | 0.65 | 73% | 78% | 86% | 20% | 93% | 504 | 2,026 | 1% | 197,651 |
| recursive_256 | Recursive | 256 chars, 50 overlap | 76% | 0.59 | 70% | 76% | 82% | 20% | 99% | 206 | 5,318 | 0% | 217,782 |
| fixed_256 | Fixed size | 256 chars, no overlap | 66% | 0.51 | 61% | 66% | 86% | 17% | 88% | 267 | 3,707 | 0% | 199,934 |

## Charts

![01_ranking_recall5](charts/01_ranking_recall5.png)

![02_quality_vs_cost](charts/02_quality_vs_cost.png)

![03_equal_token_budget](charts/03_equal_token_budget.png)

![04_size_and_overlap](charts/04_size_and_overlap.png)

![05_by_question_type](charts/05_by_question_type.png)

![06_by_document](charts/06_by_document.png)

![07_embedder_truncation](charts/07_embedder_truncation.png)

![08_table_handling](charts/08_table_handling.png)

![09_retriever_check](charts/09_retriever_check.png)

## Is the difference real? (paired comparison with the current app setting)

Each strategy minus recursive_1000_per_page on the same 168 answerable questions. The interval is a 95% paired bootstrap (5,000 resamples); if it excludes 0 the difference is unlikely to be luck. Wins/losses count questions where recall@5 went up/down.

| Strategy | Recall@5 difference | 95% interval | Questions better | Questions worse | Verdict |
| --- | --- | --- | --- | --- | --- |
| fixed_1000_o200 | +6.4 pts | +2.0 to +11.3 | 16 | 3 | better |
| small_to_big | +4.4 pts | -0.1 to +9.2 | 15 | 6 | no clear difference |
| semantic_p95 | +3.2 pts | -1.3 to +7.9 | 13 | 6 | no clear difference |
| section | +3.1 pts | -0.1 to +6.6 | 7 | 2 | no clear difference |
| token_256 | +2.8 pts | -2.0 to +7.8 | 13 | 6 | no clear difference |
| sentence_6 | +2.8 pts | -1.5 to +7.4 | 11 | 6 | no clear difference |
| paragraph | +2.5 pts | -1.1 to +6.2 | 8 | 4 | no clear difference |
| semantic_p90 | +2.1 pts | -3.2 to +7.4 | 14 | 9 | no clear difference |
| recursive_1000 | -0.1 pts | -3.5 to +3.3 | 5 | 4 | no clear difference |
| sentence_3 | -1.1 pts | -6.8 to +4.9 | 13 | 16 | no clear difference |
| token_128 | -1.7 pts | -6.0 to +2.7 | 9 | 10 | no clear difference |
| fixed_1000 | -2.3 pts | -8.2 to +3.2 | 13 | 13 | no clear difference |
| recursive_512_headers | -2.8 pts | -8.5 to +2.9 | 12 | 17 | no clear difference |
| page | -3.2 pts | -10.4 to +3.8 | 16 | 19 | no clear difference |
| sentence_window | -3.2 pts | -9.1 to +2.5 | 13 | 20 | no clear difference |
| fixed_512_o100 | -3.7 pts | -9.4 to +1.9 | 10 | 15 | no clear difference |
| recursive_512 | -4.2 pts | -9.6 to +1.0 | 9 | 16 | no clear difference |
| sliding_512_s128 | -5.0 pts | -10.1 to -0.3 | 7 | 14 | worse |
| fixed_512 | -9.2 pts | -15.5 to -3.1 | 9 | 28 | worse |
| recursive_256 | -12.9 pts | -19.5 to -6.6 | 7 | 33 | worse |
| fixed_256 | -22.1 pts | -29.0 to -15.0 | 6 | 48 | worse |

## Results per document

### Retrieval-Augmented Generation for Large Language Models: A Survey

Winner: **small_to_big** (82% recall@5); current app setting: 67%.

| Strategy | Recall@5 | Hit@5 | MRR | @1200 tok | Evidence intact | Chunks | Avg tokens |
| --- | --- | --- | --- | --- | --- | --- | --- |
| small_to_big | 82% | 88% | 0.81 | 82% | 100% | 727 | 48 |
| fixed_1000_o200 | 80% | 88% | 0.74 | 80% | 100% | 278 | 152 |
| token_256 | 78% | 85% | 0.74 | 78% | 100% | 266 | 147 |
| fixed_1000 | 78% | 85% | 0.66 | 81% | 100% | 250 | 140 |
| semantic_p95 | 76% | 85% | 0.73 | 73% | 100% | 233 | 150 |
| recursive_512_headers | 72% | 85% | 0.71 | 80% | 100% | 446 | 96 |
| sentence_6 | 72% | 79% | 0.73 | 74% | 100% | 349 | 118 |
| sentence_window | 72% | 85% | 0.74 | 73% | 100% | 1185 | 30 |
| section | 72% | 82% | 0.69 | 78% | 100% | 292 | 126 |
| recursive_1000 | 72% | 82% | 0.64 | 73% | 100% | 284 | 130 |
| semantic_p90 | 71% | 79% | 0.63 | 71% | 100% | 257 | 136 |
| sliding_512_s128 | 69% | 79% | 0.67 | 71% | 100% | 999 | 120 |
| paragraph | 69% | 76% | 0.67 | 75% | 100% | 304 | 116 |
| sentence_3 | 69% | 82% | 0.71 | 72% | 100% | 662 | 74 |
| recursive_512 | 68% | 82% | 0.65 | 78% | 100% | 446 | 82 |
| recursive_1000_per_page | 67% | 76% | 0.58 | 72% | 100% | 286 | 128 |
| token_128 | 67% | 82% | 0.73 | 72% | 100% | 391 | 100 |
| page | 66% | 70% | 0.58 | 52% | 100% | 161 | 217 |
| fixed_512_o100 | 65% | 76% | 0.63 | 69% | 100% | 407 | 103 |
| recursive_256 | 62% | 79% | 0.59 | 66% | 100% | 757 | 50 |
| fixed_512 | 58% | 70% | 0.58 | 58% | 93% | 355 | 99 |
| fixed_256 | 50% | 61% | 0.45 | 53% | 89% | 570 | 62 |

### Trace-based Just-in-Time Type Specialization for Dynamic Languages (PLDI 2009)

Winner: **page** (94% recall@5); current app setting: 85%.

| Strategy | Recall@5 | Hit@5 | MRR | @1200 tok | Evidence intact | Chunks | Avg tokens |
| --- | --- | --- | --- | --- | --- | --- | --- |
| page | 94% | 94% | 0.73 | 55% | 100% | 32 | 681 |
| fixed_1000_o200 | 90% | 90% | 0.67 | 87% | 100% | 122 | 219 |
| paragraph | 90% | 90% | 0.61 | 90% | 100% | 150 | 145 |
| section | 89% | 90% | 0.76 | 92% | 100% | 138 | 163 |
| semantic_p95 | 89% | 90% | 0.61 | 76% | 100% | 88 | 248 |
| recursive_1000_per_page | 85% | 87% | 0.74 | 85% | 100% | 136 | 168 |
| semantic_p90 | 85% | 87% | 0.62 | 82% | 100% | 101 | 216 |
| recursive_1000 | 85% | 87% | 0.74 | 85% | 100% | 135 | 170 |
| sentence_6 | 85% | 87% | 0.62 | 89% | 100% | 189 | 134 |
| small_to_big | 85% | 87% | 0.70 | 78% | 100% | 456 | 48 |
| token_256 | 84% | 84% | 0.67 | 84% | 100% | 105 | 234 |
| token_128 | 81% | 84% | 0.63 | 84% | 100% | 191 | 128 |
| fixed_1000 | 81% | 81% | 0.63 | 81% | 97% | 101 | 217 |
| sentence_window | 77% | 81% | 0.69 | 80% | 100% | 873 | 25 |
| sentence_3 | 74% | 74% | 0.57 | 87% | 100% | 445 | 70 |
| sliding_512_s128 | 74% | 74% | 0.60 | 83% | 100% | 665 | 121 |
| recursive_512 | 74% | 77% | 0.60 | 83% | 100% | 257 | 91 |
| fixed_512 | 74% | 77% | 0.62 | 82% | 94% | 180 | 122 |
| recursive_256 | 69% | 71% | 0.52 | 77% | 100% | 486 | 50 |
| fixed_512_o100 | 69% | 71% | 0.54 | 76% | 100% | 219 | 122 |
| fixed_256 | 68% | 71% | 0.54 | 75% | 92% | 342 | 65 |
| recursive_512_headers | 66% | 71% | 0.61 | 90% | 100% | 257 | 117 |

### FIA Formula 1 Power Unit Financial Regulations, Issue 1 (16 August 2022)

Winner: **fixed_1000_o200** (98% recall@5); current app setting: 94%.

| Strategy | Recall@5 | Hit@5 | MRR | @1200 tok | Evidence intact | Chunks | Avg tokens |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fixed_1000_o200 | 98% | 100% | 0.81 | 98% | 100% | 260 | 168 |
| token_256 | 98% | 100% | 0.80 | 98% | 100% | 209 | 193 |
| sentence_6 | 98% | 100% | 0.87 | 98% | 100% | 321 | 132 |
| semantic_p90 | 97% | 97% | 0.84 | 95% | 100% | 210 | 171 |
| semantic_p95 | 97% | 97% | 0.82 | 92% | 100% | 194 | 185 |
| recursive_1000 | 95% | 97% | 0.88 | 98% | 100% | 264 | 148 |
| recursive_1000_per_page | 94% | 97% | 0.85 | 97% | 100% | 282 | 135 |
| small_to_big | 93% | 97% | 0.73 | 93% | 100% | 907 | 40 |
| token_128 | 92% | 97% | 0.85 | 97% | 100% | 346 | 116 |
| section | 92% | 94% | 0.81 | 97% | 100% | 291 | 131 |
| paragraph | 90% | 94% | 0.77 | 96% | 100% | 288 | 125 |
| sentence_3 | 90% | 97% | 0.84 | 95% | 100% | 694 | 73 |
| fixed_1000 | 89% | 90% | 0.73 | 89% | 97% | 222 | 163 |
| fixed_512_o100 | 88% | 94% | 0.74 | 88% | 100% | 437 | 101 |
| recursive_512_headers | 88% | 94% | 0.82 | 88% | 100% | 468 | 103 |
| sliding_512_s128 | 87% | 87% | 0.85 | 98% | 100% | 1247 | 104 |
| page | 87% | 87% | 0.74 | 73% | 100% | 133 | 270 |
| recursive_512 | 87% | 94% | 0.79 | 91% | 100% | 468 | 82 |
| sentence_window | 83% | 84% | 0.72 | 92% | 100% | 1318 | 27 |
| fixed_512 | 80% | 84% | 0.64 | 87% | 91% | 365 | 99 |
| recursive_256 | 65% | 71% | 0.59 | 73% | 100% | 917 | 42 |
| fixed_256 | 62% | 68% | 0.50 | 69% | 90% | 659 | 56 |

### Uber Technologies Form 10-Q, quarter ended 31 March 2022

Winner: **fixed_1000_o200** (77% recall@5); current app setting: 68%.

| Strategy | Recall@5 | Hit@5 | MRR | @1200 tok | Evidence intact | Chunks | Avg tokens |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fixed_1000_o200 | 77% | 77% | 0.61 | 81% | 100% | 672 | 168 |
| paragraph | 77% | 77% | 0.59 | 81% | 100% | 767 | 121 |
| section | 77% | 77% | 0.58 | 87% | 100% | 820 | 119 |
| small_to_big | 77% | 77% | 0.62 | 77% | 100% | 2360 | 39 |
| sentence_3 | 76% | 77% | 0.60 | 79% | 100% | 1507 | 89 |
| recursive_512_headers | 74% | 74% | 0.57 | 90% | 100% | 1404 | 95 |
| fixed_512_o100 | 73% | 74% | 0.49 | 80% | 100% | 1196 | 95 |
| sentence_6 | 73% | 74% | 0.54 | 79% | 100% | 672 | 162 |
| semantic_p90 | 71% | 71% | 0.55 | 71% | 100% | 475 | 191 |
| fixed_512 | 69% | 71% | 0.58 | 77% | 100% | 985 | 94 |
| sentence_window | 68% | 68% | 0.54 | 68% | 100% | 2900 | 31 |
| token_256 | 68% | 68% | 0.53 | 68% | 100% | 502 | 206 |
| semantic_p95 | 68% | 68% | 0.57 | 65% | 100% | 433 | 210 |
| recursive_1000_per_page | 68% | 68% | 0.58 | 84% | 100% | 808 | 121 |
| token_128 | 66% | 68% | 0.53 | 68% | 100% | 888 | 116 |
| recursive_512 | 65% | 65% | 0.50 | 74% | 100% | 1404 | 73 |
| fixed_1000 | 61% | 61% | 0.49 | 61% | 97% | 561 | 163 |
| recursive_1000 | 61% | 61% | 0.52 | 76% | 100% | 774 | 127 |
| recursive_256 | 59% | 61% | 0.52 | 68% | 100% | 2567 | 41 |
| page | 58% | 58% | 0.47 | 48% | 100% | 221 | 411 |
| sliding_512_s128 | 58% | 58% | 0.56 | 74% | 100% | 3593 | 99 |
| fixed_256 | 56% | 58% | 0.40 | 65% | 97% | 1854 | 50 |

### Understanding Climate Change

Winner: **fixed_1000_o200** (100% recall@5); current app setting: 100%.

| Strategy | Recall@5 | Hit@5 | MRR | @1200 tok | Evidence intact | Chunks | Avg tokens |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fixed_1000_o200 | 100% | 100% | 0.96 | 100% | 100% | 90 | 163 |
| fixed_512_o100 | 100% | 100% | 0.97 | 100% | 100% | 175 | 85 |
| recursive_512 | 100% | 100% | 0.97 | 100% | 100% | 214 | 59 |
| recursive_1000_per_page | 100% | 100% | 0.96 | 100% | 100% | 99 | 121 |
| recursive_1000 | 100% | 100% | 0.95 | 100% | 100% | 92 | 132 |
| paragraph | 100% | 100% | 0.95 | 100% | 100% | 107 | 109 |
| token_256 | 100% | 100% | 0.92 | 100% | 100% | 53 | 252 |
| sentence_3 | 100% | 100% | 0.97 | 100% | 100% | 452 | 39 |
| sentence_6 | 100% | 100% | 0.92 | 100% | 100% | 181 | 77 |
| sliding_512_s128 | 100% | 100% | 0.97 | 100% | 100% | 563 | 84 |
| section | 100% | 100% | 0.95 | 100% | 100% | 184 | 64 |
| recursive_512_headers | 100% | 100% | 0.95 | 100% | 100% | 214 | 70 |
| semantic_p90 | 100% | 100% | 0.93 | 100% | 100% | 97 | 121 |
| semantic_p95 | 100% | 100% | 0.92 | 100% | 100% | 66 | 177 |
| token_128 | 100% | 100% | 0.91 | 100% | 100% | 105 | 127 |
| sentence_window | 98% | 100% | 0.97 | 100% | 100% | 904 | 13 |
| small_to_big | 98% | 100% | 0.90 | 100% | 100% | 591 | 20 |
| fixed_1000 | 94% | 94% | 0.77 | 94% | 94% | 72 | 164 |
| page | 94% | 94% | 0.88 | 94% | 100% | 33 | 354 |
| recursive_256 | 94% | 97% | 0.71 | 97% | 97% | 591 | 22 |
| fixed_512 | 87% | 87% | 0.85 | 87% | 87% | 141 | 85 |
| fixed_256 | 68% | 74% | 0.63 | 69% | 71% | 282 | 43 |

## Results by question type

| Strategy | comparison | factual | false_premise | multi_hop | paraphrased | table |
| --- | --- | --- | --- | --- | --- | --- |
| fixed_1000_o200 | 92% | 91% | 0% | 86% | 90% | 82% |
| small_to_big | 92% | 89% | 0% | 75% | 80% | 86% |
| semantic_p95 | 79% | 88% | 0% | 80% | 90% | 82% |
| section | 83% | 89% | 0% | 68% | 85% | 82% |
| token_256 | 100% | 92% | 0% | 61% | 80% | 64% |
| sentence_6 | 83% | 88% | 0% | 81% | 90% | 75% |
| paragraph | 83% | 87% | 0% | 81% | 70% | 86% |
| semantic_p90 | 79% | 90% | 0% | 68% | 80% | 73% |
| recursive_1000_per_page | 83% | 86% | 0% | 74% | 85% | 73% |
| recursive_1000 | 83% | 87% | 0% | 74% | 90% | 64% |
| sentence_3 | 83% | 87% | 0% | 74% | 60% | 70% |
| token_128 | 83% | 85% | 0% | 68% | 72% | 73% |
| fixed_1000 | 92% | 84% | 0% | 74% | 80% | 68% |
| recursive_512_headers | 83% | 84% | 0% | 61% | 97% | 59% |
| page | 75% | 82% | 0% | 68% | 70% | 82% |
| sentence_window | 92% | 85% | 0% | 61% | 67% | 64% |
| fixed_512_o100 | 83% | 85% | 0% | 74% | 55% | 62% |
| recursive_512 | 83% | 83% | 0% | 69% | 72% | 64% |
| sliding_512_s128 | 83% | 85% | 0% | 62% | 60% | 55% |
| fixed_512 | 83% | 76% | 0% | 61% | 67% | 68% |
| recursive_256 | 75% | 75% | 0% | 55% | 58% | 57% |
| fixed_256 | 71% | 63% | 0% | 69% | 38% | 55% |

## Table handling (experiment B, table questions, text chunker fixed_1000_o200)

| table_mode | Recall@5 | Hit@5 | MRR |
| --- | --- | --- | --- |
| none | 64% | 64% | 0.45 |
| rows | 82% | 82% | 0.60 |
| whole | 82% | 82% | 0.61 |

## Retriever sensitivity (experiment C)

| strategy | retriever | Recall@5 | Hit@5 | MRR |
| --- | --- | --- | --- | --- |
| fixed_1000_o200 | bm25 | 88% | 90% | 0.75 |
| fixed_1000_o200 | dense | 82% | 83% | 0.65 |
| fixed_1000_o200 | hybrid | 89% | 91% | 0.76 |
| recursive_1000_per_page | bm25 | 84% | 87% | 0.73 |
| recursive_1000_per_page | dense | 76% | 79% | 0.65 |
| recursive_1000_per_page | hybrid | 83% | 85% | 0.74 |
| semantic_p95 | bm25 | 88% | 90% | 0.75 |
| semantic_p95 | dense | 73% | 76% | 0.60 |
| semantic_p95 | hybrid | 86% | 88% | 0.73 |
| small_to_big | bm25 | 86% | 88% | 0.69 |
| small_to_big | dense | 82% | 85% | 0.67 |
| small_to_big | hybrid | 87% | 90% | 0.75 |

## Answer quality (LLM-generated answers, judged)

Not run yet. On your laptop run `python -m chunking_benchmark.generate`, then this report again.

## Appendix: all questions and expected answers

### RAG survey

| ID | Type | Question | Expected answer | Pages |
| --- | --- | --- | --- | --- |
| rag-01 | factual | What limitations of large language models motivate the use of Retrieval-Augmented Generation? | Hallucination, outdated knowledge, and non-transparent, untraceable reasoning processes; RAG adds knowledge from external databases to improve accuracy and credibility. | 1, 3 |
| rag-02 | factual | What are the three main stages of Naive RAG, and what happens in each stage? | Indexing (clean, extract, chunk, embed and store documents), retrieval (embed the query with the same model and fetch the top K most similar chunks) and generation (the query and retrieved chunks are combined into a prompt for the LLM). | 3 |
| rag-03 | paraphrased | How does a RAG system find document passages that match the meaning of a user's question? | It encodes the query with the same encoding model used for indexing, computes similarity between the query vector and chunk vectors, and retrieves the top K most similar chunks. | 3 |
| rag-06 | factual | What are the three groups of drawbacks of Naive RAG? | Retrieval challenges (poor precision and recall), generation difficulties (hallucination, irrelevance, toxicity or bias) and augmentation hurdles (disjointed outputs, redundancy, repetition). | 3 |
| rag-07 | factual | Which indexing techniques does Advanced RAG use to tackle indexing issues? | A sliding window approach, fine-grained segmentation and the incorporation of metadata. | 3 |
| rag-08 | paraphrased | Why might giving an LLM all the retrieved documents make its answer worse, and what can be done about it? | Feeding all relevant documents can cause information overload that dilutes focus on key details; post-retrieval work reranks chunks and compresses or shortens the context to keep the essential information. | 4 |
| rag-09 | factual | What new modules does Modular RAG introduce? | Search, RAG-Fusion, Memory, Routing, Predict and Task Adapter modules. | 4, 5 |
| rag-10 | factual | Which Modular RAG patterns replace the Retrieve-Read process with alternatives? | Rewrite-Retrieve-Read, Generate-Read and Recite-Read, among other rearranged module patterns. | 5, 9 |
| rag-11 | comparison | How do Naive RAG, Advanced RAG, and Modular RAG differ? | Naive RAG is a basic retrieve-read pipeline; Advanced RAG adds pre-retrieval and post-retrieval optimisation; Modular RAG adds specialised, replaceable modules and flexible flows such as iterative and adaptive retrieval. | 3, 4, 5, 9 |
| rag-12 | paraphrased | What analogy does the paper use to contrast RAG with fine-tuning? | RAG is like giving a model a tailored textbook to look things up in; fine-tuning is like a student internalising knowledge over time. | 5 |
| rag-13 | comparison | How does RAG differ from fine-tuning when knowledge changes, and can the two approaches be combined? | RAG suits dynamic knowledge because the external store can be updated without retraining, while fine-tuning bakes knowledge in and needs retraining; the two are complementary and can be combined. | 5 |
| rag-14 | factual | What did studies find when comparing RAG with unsupervised fine-tuning for new and existing knowledge? | RAG consistently outperformed unsupervised fine-tuning for both existing and entirely new knowledge; LLMs struggle to learn new facts through unsupervised fine-tuning. | 5 |
| rag-15 | table | According to Table I, what are RAPTOR's retrieval source, data type, granularity, augmentation stage, and retrieval process? | Dataset-base source, text data, chunk granularity, inference stage, recursive retrieval process. | 6 |
| rag-16 | table | In Table I, what retrieval granularity does DenseX use, and what is its retrieval source? | Proposition granularity, retrieved from FactoidWiki. | 6 |
| rag-17 | table | According to Table I, which retrieval process does FLARE use? | Adaptive retrieval (search engine and Wikipedia sources, sentence granularity, tuning stage). | 6 |
| rag-18 | table | Which retrieval source and granularity does Table I list for KnowledGPT? | A knowledge graph (KG) data type with triplet granularity, applied at inference with a multi-time retrieval process. | 6 |
| rag-19 | multi_hop | Which retrieval process does RAPTOR use in Table I, and which metrics does the paper identify for evaluating retrieval quality? | RAPTOR uses a recursive retrieval process; retrieval quality is evaluated with Hit Rate, MRR and NDCG. | 6, 10, 12, 14 |
| rag-20 | factual | Why are PDFs containing tables difficult for conventional RAG systems? | Chunking can separate or corrupt tables and mixed text-and-table data complicates similarity searches; approaches include Text-2-SQL queries and converting tables to text. | 3, 4, 7 |
| rag-21 | factual | What retrieval granularities are discussed, from finest to coarsest? | Token, phrase, sentence, proposition, chunk and document (and entity, triplet and sub-graph for knowledge graphs). | 8 |
| rag-22 | factual | How does the paper define propositions as a retrieval unit? | Propositions are atomic expressions in the text, each encapsulating a unique factual segment in a concise, self-contained natural language format. | 8 |
| rag-23 | factual | What are the trade-offs between larger and smaller chunks, and how does Small2Big address context limitations? | Larger chunks capture more context but add noise and cost; smaller chunks lose context. Small2Big retrieves small units (sentences) and supplies the preceding and following sentences as context. | 8 |
| rag-24 | false_premise | What exact chunk size and overlap does the paper recommend as universally optimal for all RAG applications? | None; the paper only notes common fixed token sizes (100, 256, 512) and the trade-off between context and noise, and recommends no universal setting. | 8 |
| rag-25 | factual | What metadata can be attached to chunks to filter retrieval? | Metadata such as page number, file name, author, category and timestamp, which can be used to filter retrieval. | 8 |
| rag-27 | factual | What structural index types does the paper describe? | A hierarchical index structure (parent-child nodes with summaries) and a knowledge graph index. | 8 |
| rag-28 | factual | Which query expansion techniques are described? | Multi-query, sub-query and Chain-of-Verification (CoVe). | 4, 8 |
| rag-30 | factual | What problem arises when relevant information is placed in the middle of a long context? | The "lost in the middle" problem: LLMs attend mostly to the beginning and end of long texts and overlook the middle. | 10 |
| rag-32 | comparison | What is the difference between iterative, recursive, and adaptive retrieval? | Iterative retrieval alternates retrieval and generation; recursive retrieval refines queries or breaks problems into sub-problems; adaptive retrieval lets the LLM decide whether and when to retrieve and when to stop. | 4, 5, 10, 11 |
| rag-33 | factual | Which systems are examples of adaptive retrieval? | FLARE and Self-RAG; Self-RAG uses reflection tokens to decide when to retrieve. | 5, 6, 11, 12 |
| rag-34 | factual | What is the difference between context relevance, answer faithfulness, and answer relevance? | Context relevance: retrieved context is precise and specific; answer faithfulness: the answer stays consistent with the retrieved context; answer relevance: the answer addresses the posed question. | 12, 14, 15 |
| rag-35 | factual | What four abilities does the paper say a RAG system needs? | Noise robustness, negative rejection, information integration and counterfactual robustness. | 12, 14, 15 |
| rag-36 | paraphrased | If retrieved passages do not contain enough information to answer a question, what ability checks whether the system avoids answering? | Negative rejection: refraining from answering when retrieved documents lack the necessary knowledge. | 12, 14, 15 |
| rag-37 | factual | Which automated evaluation tools for RAG are named? | RAGAS, ARES and TruLens. | 14, 15 |
| rag-38 | factual | What does the paper say about including irrelevant documents in the context? | Counterintuitively, including irrelevant documents can unexpectedly increase accuracy by over 30%, contrary to the assumption that it reduces quality. | 14 |
| rag-39 | unanswerable | What exact ChromaDB collection name and local database folder does this paper prescribe for implementing its RAG system? | Not in the document; the paper prescribes no implementation settings. |  |
| rag-40 | unanswerable | What are the exact steps given in this paper for creating a Groq API key and storing it in a .env file? | Not in the document; the paper gives no Groq setup procedure. |  |
| rag-41 | unanswerable | What GPU hardware and training budget did the authors use to train their own RAG model? | Not in the document; the paper is a survey and does not train a model. |  |

### TraceMonkey paper

| ID | Type | Question | Expected answer | Pages |
| --- | --- | --- | --- | --- |
| tm-01 | factual | Why are dynamic languages like JavaScript harder to compile than statically typed ones? | No concrete type information is available, so traditional compilers must emit generic code that handles all possible type combinations at runtime. | 1 |
| tm-02 | factual | What speedups did the authors measure for their JavaScript compiler in the abstract? | Speedups of 10x and more for certain benchmark programs. | 1 |
| tm-03 | factual | What is a trace in this system? | A hot (frequently executed) bytecode sequence that the system records and compiles to fast native code. | 1 |
| tm-04 | paraphrased | At what level of granularity does the compiler work, compared with method-based compilers, and why? | It operates on individual loops rather than methods, because programs are expected to spend most of their time in hot loops. | 1 |
| tm-05 | factual | What does it mean for a hot loop to be type-stable? | The types of values in the loop are invariant across iterations, e.g. loop counters that start as integers remain integers. | 1 |
| tm-06 | factual | What happens when one of a compiled trace's guards fails? | The trace exits; if that exit becomes hot, the VM can record a branch trace from it to cover the new path. | 2, 4 |
| tm-07 | paraphrased | What goes wrong with nested loops in a naive tracing VM, and how do the authors solve it? | Tracing the outer loop inside the inner loop's tree causes unintended tail duplication that can overflow the code cache; they solve it by recording nested trace trees, where the outer trace calls the inner tree. | 2 |
| tm-08 | factual | What is the name of the tracing VM, and which interpreter is it built on? | TraceMonkey, built on the SpiderMonkey JavaScript interpreter. | 2 |
| tm-09 | factual | What speedup range does TraceMonkey achieve for traceable programs according to the introduction? | A 2x to 20x speedup for traceable programs. | 2 |
| tm-11 | factual | After how many crossings does a loop become hot in TraceMonkey? | After 2 crossings of the loop back edge. | 2 |
| tm-12 | factual | What is an entry type map? | A map giving the required types of variables used on the trace before they are defined; it works much like a function signature, e.g. (x: int, b: boolean). | 4 |
| tm-13 | factual | In what representation are TraceMonkey traces recorded? | Trace-flavored SSA LIR (low-level intermediate representation), where phi nodes appear only at the entry point. | 4 |
| tm-14 | factual | What are guard instructions? | Conditional exit LIR instructions generated for every control-flow branch, which exit the trace if control flow differs from what was recorded. | 4 |
| tm-15 | factual | How does TraceMonkey represent JavaScript numbers on trace? | It supports two representations, integers and doubles, using integers as much as possible and switching to doubles when needed. | 5 |
| tm-16 | factual | What is the oracle used for? | It records variables observed to sometimes hold non-integer values, and is consulted before speculating that Number values are integers. | 5 |
| tm-17 | factual | How does blacklisting work, and what thresholds are used? | After a failed trace the VM waits until the point is passed a few more times (32) before retrying; after 2 failures the fragment is blacklisted and never traced again. | 6 |
| tm-18 | factual | How is blacklisting made cheap for small loops? | By patching the bytecode: the loop-header no-op that calls the trace monitor is replaced with a regular no-op. | 6 |
| tm-19 | factual | How is the blacklisting algorithm modified for nested trace trees? | When an outer tree aborts because the inner tree isn't ready, its blacklist counter is later decremented ("forgiving" it) once the inner tree finishes a trace, and the backoff is undone. | 7 |
| tm-20 | factual | How many passes over the trace do the optimization filters need? | Two loop passes: one forward and one backward. | 8 |
| tm-21 | factual | What kind of register allocator is used? | A simple greedy register allocator making a single backward pass, spilling the oldest register-carried value. | 8 |
| tm-22 | table | In the SpiderMonkey tagged value table, what does tag xx1 represent? | A number stored as a 31-bit integer representation. | 8 |
| tm-23 | factual | What is trace stitching? | Transitioning from a trace to a branch trace at a side exit without going through the monitor; the exiting trace writes live register values back to its activation record, which the branch trace reuses. | 9 |
| tm-25 | factual | Which benchmark suite was used for the evaluation, and how many programs does it contain? | SunSpider, with 26 short-running JavaScript programs (under 250 ms, average 26 ms). | 10 |
| tm-26 | factual | Which VMs were compared against TraceMonkey in the evaluation? | SpiderMonkey (baseline interpreter), SquirrelFish Extreme (Apple WebKit) and V8 (Google). | 10, 11, 13 |
| tm-27 | factual | On how many of the SunSpider benchmarks is TraceMonkey the fastest VM? | 9 of the 26 benchmarks. | 10 |
| tm-28 | table | How many loops, trees and traces does crypto-aes have, and what speedup does it get? | 50 loops, 72 trees and 78 traces (19 aborts), with a 1.64x speedup. | 12 |
| tm-29 | table | What speedup does bitops-bitwise-and achieve? | 25.20x (1 loop, 1 tree, 1 trace). | 12 |
| tm-30 | table | How many traces does access-nbody form? | 18 traces (8 loops, 16 trees, 5 aborts), with a 4.19x speedup. | 12 |
| tm-31 | factual | Why does TraceMonkey get little or no speedup on some benchmarks? | It does not trace recursion, eval and some C-implemented functions, or regular-expression replace callbacks, so those benchmarks run mostly in the interpreter. | 11 |
| tm-32 | multi_hop | How many cycles per bytecode do the interpreter and native traces take, and after how many runs does compiling a trace break even? | About 35 cycles per bytecode in the interpreter versus about 9 on native traces (3.9x); with 6950 cycles to record and compile a bytecode, a trace breaks even after about 270 runs. | 12 |
| tm-33 | multi_hop | Which earlier systems are the closest related work, and how do they differ from TraceMonkey? | Rigo's Psyco (Python) does not identify hot loops or inline calls; LuaJIT uses less aggressive type speculation and does not nest traces for nested loops. | 12 |
| tm-34 | unanswerable | How much memory does the TraceMonkey trace cache use on a mobile phone? | Not in the document. |  |
| tm-35 | unanswerable | What speedup does TraceMonkey achieve on the Octane benchmark suite? | Not in the document; only SunSpider is evaluated. |  |

### F1 regulations

| ID | Type | Question | Expected answer | Pages |
| --- | --- | --- | --- | --- |
| f1-01 | factual | When do the Power Unit Financial Regulations come into force? | On 1 January 2023, for Power Units supplied to F1 teams from 2026 onwards. | 2 |
| f1-02 | factual | What are the three objectives of the Power Unit Financial Regulations? | To promote long-term competitive balance and long-term sporting fairness of the Championship in respect of Power Units, and to ensure the long-term financial stability and sustainability of Power Unit Manufacturers. | 2 |
| f1-04 | factual | Who can amend or supplement the regulations? | The FIA World Motor Sport Council, after periodic review by the Cost Cap Administration. | 3, 38, 44 |
| f1-05 | factual | What is the Power Unit Cost Cap for the reporting periods ending in 2023, 2024 and 2025? | US$95,000,000, adjusted for indexation. | 4 |
| f1-06 | factual | What is the Power Unit Cost Cap from the 2026 reporting period onwards? | US$130,000,000, adjusted for indexation, for 2026 and each later full year reporting period. | 4 |
| f1-07 | paraphrased | When must other group entities be included in a manufacturer's Reporting Group? | When the Power Unit Manufacturer itself has incurred less than 95% of the costs of the Power Unit Activities undertaken by or on its behalf in the period. | 4 |
| f1-08 | factual | Which costs are excluded from Relevant Costs in relation to heritage assets? | All costs directly attributable to Heritage Asset Activities, plus any provable portion of Heritage Asset Personnel consideration relating to those activities. | 5 |
| f1-09 | factual | What is the cap on Employee Bonus Costs that can be excluded? | The lower of 20% of Total Fixed Employee Remuneration and US$7,500,000 (adjusted for indexation), plus related employer social security contributions. | 6 |
| f1-10 | factual | Above what share of Total Employee Remuneration are mandatory employer social security contributions excluded? | The amount by which mandatory contributions exceed 13.8% of Total Employee Remuneration. | 6 |
| f1-11 | factual | Are depreciation and foreign exchange gains or losses included in Relevant Costs? | No; depreciation, amortisation, impairment and revaluation or disposal amounts, and FX gains and losses recognised in profit or loss, are excluded. | 6 |
| f1-12 | factual | What is the maximum exclusion for consideration paid to a Reassigned Employee? | A maximum aggregate of US$3,000,000, adjusted for indexation. | 8 |
| f1-13 | factual | At what value must Related Party Transactions be included in Relevant Costs? | At not less than Fair Value. | 8, 9 |
| f1-14 | factual | When must Research and Development costs for Power Unit Activities be recognised? | In the reporting period in which they are incurred; deferred R&D must be adjusted back into that period. | 9 |
| f1-15 | factual | What downward adjustment is allowed for Eligible External Manufacturing Costs? | 35% of those costs, capped at US$20m for 2023 to 2025 and US$30m from 2026, adjusted for indexation. | 11, 32, 33 |
| f1-16 | factual | What upward adjustment may a manufacturer choose to make in 2023 and 2024? | Up to US$15,000,000 (adjusted for indexation), with an equal and opposite downward adjustment in the following period. | 11 |
| f1-17 | factual | What downward adjustments can a New Power Unit Manufacturer make? | US$10m times its Adjustment Factor in each of its N-3 and N-2 periods, and US$5m times the Adjustment Factor in its N-1 period, adjusted for indexation. | 12 |
| f1-18 | factual | Who must provide the assessment report submitted with the Full Year Reporting Documentation? | The same Independent Audit Firm that signs the manufacturer's Audited Annual Financial Statements. | 13, 48 |
| f1-19 | factual | What is the time limit for prosecuting infringements? | Five years. | 16 |
| f1-21 | paraphrased | What conditions must a complaint by one manufacturer about another meet before it is investigated? | It must identify the manufacturer and the provisions breached, be made in good faith with valid evidence, be submitted between 1 January and 30 April after the period, and be signed by the complainant's CEO and CFO. | 18 |
| f1-22 | factual | For which breaches can the Cost Cap Administration offer an accepted breach agreement? | A Procedural Breach or a Minor Overspend Breach. | 18, 29 |
| f1-23 | factual | What is the difference between a Minor Overspend Breach and a Material Overspend Breach? | A Minor Overspend is Relevant Costs exceeding the cap by less than 5%; a Material Overspend is exceeding it by 5% or more. | 25 |
| f1-24 | factual | How quickly must a manufacturer explain a Late Submission? | Within 48 hours of receiving the Late Submission Notice. | 24 |
| f1-25 | multi_hop | What penalty must be imposed for a Material Overspend Breach, and what does a Material Sporting Penalty include? | A Constructors' Championship points deduction must be imposed, plus optionally a Financial Penalty or other Material Sporting Penalties such as points deductions, test bench limits and limits on future Power Unit upgrades. | 25, 26, 27 |
| f1-26 | factual | Which factors are treated as aggravating when setting sanctions? | Bad faith, dishonesty, wilful concealment or fraud; multiple breaches; prior-period breaches; and failure to cooperate. | 26 |
| f1-28 | factual | What is the Full Year Reporting Deadline? | 19:00 CET on 31 March (or the next business day) for the period ending the previous 31 December. | 39 |
| f1-29 | factual | What is the Interim Reporting Deadline? | 19:00 CET on 30 June for the interim period ending 30 April of the same year. | 42 |
| f1-30 | factual | Who counts as Heritage Asset Personnel? | Personnel spending 90% or more of their working hours in the period on Heritage Asset Activities. | 40 |
| f1-31 | factual | How is Indexation defined for the 2023 reporting period? | The average annual G7 inflation rate for the year to 31 March 2023, as published by the IMF. | 41 |
| f1-32 | table | In Appendix 3, what is a turbocharger high speed balancing rig and how many are allowed? | A facility to rotate the turbo mainshaft and measure dynamic out of balance; quantity 1. | 56 |
| f1-33 | table | How many crankshaft grinding machines are listed as transitional capital expenditure qualifying assets? | 2 (multi-axis machines for producing PU crankshaft mains and pins). | 60 |
| f1-34 | table | What is the CNC bender listed in Appendix 3 used for? | A CNC-controlled pipe bender for pipes up to 150 mm outer diameter and 500 mm length; quantity 1. | 61 |
| f1-35 | unanswerable | What is the cost cap that applies to F1 chassis (car) spending for the teams? | Not in this document; it covers only the Power Unit cost cap. |  |
| f1-36 | unanswerable | Which Power Unit Manufacturers were found in breach of these regulations in 2023? | Not in the document. |  |

### Uber 10-Q

| ID | Type | Question | Expected answer | Pages |
| --- | --- | --- | --- | --- |
| ub-01 | table | What was Uber's total revenue for the three months ended March 31, 2022, compared with the same period in 2021? | $6,854 million in Q1 2022 versus $2,903 million in Q1 2021. | 6 |
| ub-02 | table | What was Uber's loss from operations in Q1 2022? | $(482) million, compared with $(1,524) million in Q1 2021. | 6, 27, 38 |
| ub-03 | table | What were Uber's basic and diluted net loss per share in Q1 2022? | Basic $(3.03) and diluted $(3.04) per share. | 6 |
| ub-04 | table | How much did Uber spend on research and development in Q1 2022? | $587 million, up from $515 million in Q1 2021. | 6, 38, 40 |
| ub-05 | table | What were Uber's total assets as of March 31, 2022 and December 31, 2021? | $32,812 million at March 31, 2022, down from $38,774 million at December 31, 2021. | 5 |
| ub-06 | table | How much cash and cash equivalents did Uber report on its balance sheet at March 31, 2022? | $4,184 million (versus $4,295 million at December 31, 2021). | 5 |
| ub-07 | table | What was the balance of Uber's investments line on the balance sheet at the two dates? | $11,806 million at December 31, 2021 and $6,247 million at March 31, 2022. | 5, 14 |
| ub-08 | table | What was Uber's long-term debt, net of current portion, at March 31, 2022? | $9,273 million (versus $9,276 million at December 31, 2021). | 5 |
| ub-09 | table | How did revenue split between Mobility, Delivery and Freight in Q1 2022? | Mobility $2,518 million, Delivery $2,512 million and Freight $1,824 million (2021: $853m, $1,741m, $301m). | 13 |
| ub-10 | table | How many Monthly Active Platform Consumers and Trips did Uber report for Q1 2022? | 115 million MAPCs (up 17%) and 1,713 million trips (up 18%). | 34 |
| ub-11 | table | What were Uber's Gross Bookings in Q1 2022 and how fast did they grow? | $26,449 million, up 35% (39% in constant currency) from $19,536 million. | 34 |
| ub-12 | factual | What was Uber's Adjusted EBITDA in Q1 2022? | $168 million, up $527 million year over year. | 35, 44 |
| ub-13 | factual | What was Uber's Take Rate in Q1 2022? | 25.9%. | 35 |
| ub-14 | factual | What unrealized losses on equity investments did Uber record in Q1 2022? | Grab $1.9bn, Aurora $1.7bn, Didi $1.4bn and Zomato $462m, part of a $5.6bn net unrealized loss. | 23, 35, 41 |
| ub-15 | paraphrased | Why did Uber's revenue grow faster than its Gross Bookings in Q1 2022? | A $1.5bn Freight increase from the Transplace (Tupelo Parent) acquisition, a $200m benefit from the UK Mobility accounting model change, and a $600m UK driver-claims accrual that reduced Q1 2021 revenue. | 14, 35 |
| ub-16 | factual | Why did MAPCs decline quarter over quarter at the start of 2022? | A slower start to Q1 2022 due to the Omicron variant of COVID-19; MAPCs fell 3 million (3%) quarter over quarter to 115 million. | 34 |
| ub-17 | factual | What impairment did Uber record on its investment in MLU B.V.? | An other-than-temporary impairment of $182 million, mainly due to projections of a protracted Russian recession. | 16 |
| ub-18 | factual | What subscription memberships does Uber offer? | Uber One, Uber Pass, Rides Pass and Eats Pass; fees are recognised ratably and allocated to Mobility and Delivery. | 13 |
| ub-19 | factual | What did Uber's revolving credit facility amendment of April 2022 change? | It provided about $2.2bn of commitments and extended maturity from June 13, 2023 to April 4, 2027, among other changes. | 21 |
| ub-20 | factual | What percentage of Freight Holding did Uber own at March 31, 2022? | 78% of issued and outstanding stock (75% fully diluted). | 32 |
| ub-21 | factual | What gain did Uber recognise on the sale of its ATG business, and to whom was it sold? | A $1.6 billion gain on the sale of Apparate USA LLC (the ATG Business) to Aurora Innovation in January 2021. | 23 |
| ub-22 | factual | By how much did Mobility revenue and Mobility adjusted EBITDA grow year over year? | Mobility revenue rose $1.7bn (195%) and Mobility adjusted EBITDA rose $320m (107%). | 42 |
| ub-23 | factual | How did Delivery's Take Rate change in Q1 2022? | It improved to 18.1% from 14.0%, driven by larger basket sizes among other factors. | 43 |
| ub-24 | factual | How much did Freight revenue grow and why? | By $1.5bn (506%), mainly due to the Transplace acquisition, plus growth in shippers, carriers and volumes. | 43 |
| ub-25 | factual | What drove the increase in operations and support expenses? | An increase of $151m (36%), mostly $87m higher headcount costs, $35m external contractors and $5m stock-based compensation. | 39 |
| ub-26 | factual | How much stock-based compensation expense was included in Q1 2022 net loss? | $359 million (versus $281 million in Q1 2021). | 35, 48 |
| ub-27 | multi_hop | What was Uber's net loss attributable to the company in Q1 2022, and what was the main cause? | $5.9 billion, mainly due to a $5.6 billion pre-tax unrealized loss on debt and equity securities (Grab, Aurora, Didi, Zomato). | 23, 35 |
| ub-28 | factual | What is California's AB5 test for classifying workers? | AB5 codifies the "ABC" test from Dynamex to decide whether a worker is an employee under California law. | 28 |
| ub-29 | factual | What status was claimed by the UK drivers in the Aslam and Farrar case? | That they should be classified as "workers", a category between independent contractors and employees. | 29, 33 |
| ub-30 | multi_hop | How did net cash from operating activities and free cash flow change between Q1 2021 and Q1 2022? | Operating cash flow moved from $(611)m to $15m, and free cash flow from $(682)m to $(47)m. | 34, 47 |
| ub-31 | factual | Why did Uber record an income tax benefit in Q1 2022? | The benefit rose $417m, mainly from the deferred US tax impact of the Grab and Aurora investments and US losses, offset by foreign taxes. | 41 |
| ub-32 | unanswerable | How many drivers did Uber have in India at the end of Q1 2022? | Not in the document. |  |
| ub-33 | unanswerable | What was Uber's revenue guidance for the full year 2023? | Not in the document. |  |

### Climate notes

| ID | Type | Question | Expected answer | Pages |
| --- | --- | --- | --- | --- |
| cc-01 | factual | What does the term "global climate" encompass? | The planet's overall weather patterns, including temperature, precipitation and wind patterns, over an extended period. | 1 |
| cc-02 | factual | Which natural records do scientists use to understand past climate conditions? | Ice core samples, tree rings and ocean sediments. | 1 |
| cc-03 | factual | What is oil primarily used for, according to the document? | Transportation fuels such as gasoline and diesel. | 2 |
| cc-04 | paraphrased | How does cutting down forests make the greenhouse effect worse? | Forests are carbon sinks; clearing them releases stored carbon and leaves fewer trees to absorb CO2. | 2 |
| cc-06 | factual | How do livestock contribute to greenhouse gas emissions? | Ruminants such as cows and sheep produce methane during digestion, and manure management adds methane and nitrous oxide. | 3 |
| cc-07 | factual | Which greenhouse gas is released by synthetic fertilizers? | Nitrous oxide. | 3 |
| cc-08 | factual | How much have global temperatures risen since the late 19th century? | About 1.2 °C (2.2 °F). | 3 |
| cc-09 | factual | How fast is the Arctic warming compared with the global average? | More than twice the global average rate. | 4 |
| cc-10 | factual | What flood management strategies does the document suggest? | Improved drainage systems, green infrastructure and floodplain restoration. | 4 |
| cc-11 | factual | What causes coral bleaching? | Ocean acidification and warming waters. | 5 |
| cc-12 | comparison | What is the difference between mitigation and adaptation? | Mitigation reduces or prevents greenhouse gas emissions; adaptation adjusts social, economic and environmental practices to minimise damage from climate change. | 5 |
| cc-13 | factual | What is the environmental drawback of hydroelectric power mentioned? | It can harm river ecosystems, so energy needs must be balanced with conservation. | 5 |
| cc-14 | factual | What warming limits does the Paris Agreement aim for? | Well below 2 °C above pre-industrial levels, pursuing efforts to limit warming to 1.5 °C. | 6, 10, 23 |
| cc-15 | factual | What are NDCs? | Nationally determined contributions: each country's climate action plans and targets under the Paris Agreement. | 10, 23 |
| cc-16 | factual | What do carbon capture and storage technologies do? | They capture CO2 from industrial sources and store it underground, which helps hard-to-abate sectors reach net zero. | 7 |
| cc-17 | factual | Which new solar technologies promise higher efficiency and lower costs? | Perovskite solar cells and solar paint. | 8 |
| cc-18 | factual | Why are offshore wind farms located far from shore? | Because winds there are stronger and more consistent. | 8 |
| cc-19 | factual | What is direct air capture? | A technology that removes CO2 directly from the atmosphere for storage or industrial use. | 8 |
| cc-20 | factual | What is agroforestry and what are its benefits? | Integrating trees and shrubs into farmland, which enhances biodiversity, improves soil health and sequesters carbon. | 9 |
| cc-21 | factual | Which bioengineering approaches are mentioned for carbon sequestration? | Biochar production and algae cultivation. | 12 |
| cc-22 | factual | What is ex-situ conservation? | Protecting species outside their natural habitats, e.g. in zoos, botanical gardens and seed banks. | 14 |
| cc-23 | factual | Which vector-borne diseases are affected by climate change? | Malaria, dengue fever and Lyme disease. | 15 |
| cc-24 | factual | What is environmental racism? | The disproportionate exposure of communities of colour to environmental hazards, including those worsened by climate change. | 19 |
| cc-25 | factual | What are examples of sustainable finance instruments? | Green bonds, climate funds and impact investing (ESG-based investment). | 21 |
| cc-26 | factual | How is green hydrogen produced, and which sectors could it decarbonize? | By electrolysis of water using renewable electricity; it could decarbonize hard-to-electrify sectors such as heavy industry and long-haul transport. | 22 |
| cc-27 | factual | What does the Kigali Amendment target? | Hydrofluorocarbons (HFCs), potent greenhouse gases, under the Montreal Protocol. | 24 |
| cc-28 | factual | What does the Green Climate Fund do? | It funds mitigation and adaptation projects in developing countries. | 24 |
| cc-29 | factual | What is the Conference of the Parties? | The supreme decision-making body of the UNFCCC, where signatory countries negotiate and review climate agreements. | 29 |
| cc-30 | factual | Which climate movements are named as cultural movements? | Fridays for Future, Extinction Rebellion and the Sunrise Movement. | 32 |
| cc-31 | multi_hop | Which two roles does AI play across the document's technology sections? | Optimising energy use and smart grids, predicting climate patterns and impacts, climate modelling, precision agriculture and better disaster response. | 12, 23 |
| cc-32 | multi_hop | What policy instruments are used to address climate change, and what do market-based mechanisms do? | Regulations, market-based mechanisms and voluntary agreements; market-based mechanisms such as carbon pricing and emissions trading create economic incentives to cut emissions. | 29 |
| cc-33 | unanswerable | Who is the author of this document and when was it published? | Not stated in the document. |  |
| cc-34 | unanswerable | What was the global average CO2 concentration in parts per million in 2023 according to the document? | Not in the document. |  |
