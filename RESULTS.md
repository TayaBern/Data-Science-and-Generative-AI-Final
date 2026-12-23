# Verified results (run 21 Dec 2026, scripts in the checks folder)
- Loan data: 50,000 rows, 15 predictors, no missing or duplicate rows. Split 80/20, seed 4567.
  Majority class 55.0%. Logistic 84.2% test. Random forest 100% train, 88.5% test here (88.7% in the tutor's saved output; library versions differ).
  Forest with min leaf 20: 90.3% train, 88.4% test. GBDT 88.9% train and test. GBDT errors: 653 false 1s, 461 false 0s in 10,000.
- Label: status 1 has higher credit scores (673 v 608); 0% of applicants with a default on file have status 1. Reads as approval, INFERRED, notebook does not define it.
- GBDT predicted status 1 rate by age: under 25 28.7%, 25-34 52.7%, 35-49 68.4%, 50+ 80.5%. Actual: 29.3, 50.6, 65.9, 76.3.
- Neural net (6.02), 3 seeds: 100 epochs test MSE 22,026 to 24,610, worse than predicting the mean (5,362). 1,000 epochs 2,881 to 2,951. Linear regression 2,900. 4,929 parameter net 2,786 to 2,837.
- Imbalance (6.03), 45 rare in 3,000: always normal = 98.5% accuracy. Forest top 100 finds 13, random sample of 100 finds 1.5 on average.
- Leakage: scaling before split 84.10% v 84.12% clean. SMOTE before split macro F1 0.99, recall 0.99; clean macro F1 0.58 to 0.66, recall 0.18 to 0.31.
- Notebook 8.01 (transformers): the custom head has one output neuron but the prediction uses argmax across it, so the answer is always class 0, printed "positive". Confirmed on 100,000 random scores (notebook_801_check.py). Thresholding at 0 gives both answers. The full BERT notebook was NOT trained or run. The printed loss is also reset for each batch.

## Added 22 December 2026 (extra_checks.py, repeated_split_check.py)
- Five-fold CV on 40,000 training rows, accuracy: logistic 83.8%, forest 88.3%, forest leaf 20 88.1%, boosting 88.7%.
- Threshold chosen on cross-validated training predictions: assumed cost ratio 5:1 gives 0.81; test false 1s 653 to 138, false 0s 461 to 1,501. Ratio 10:1 gives 0.88 (65 and 2,103).
- Wrong 0 rate among label 1, under 25 v 50 and over: logistic 29.2% v 3.2%; boosting 21.7% v 2.6%; boosting without age 21.9% v 2.7%; without age, credit history and years employed 14.4% v 4.9% (accuracy 87.3%).
- Auto-decide above 90% or below 10%: 5,505 of 10,000, 52 disagree with the label.
- Logistic coefficient on interest rate is positive (+0.35 standardised), counter-intuitive.
- Notebook 6_03 data, 20 random splits, 200 trees: forest top 100 averages 17.6 (13 to 22), logistic 10.25 (5 to 14), forest ahead in 20 of 20.
- Limit: the test set had already been looked at in loan_check.py, so test figures are illustrative.
- residual_sample_check.py: after the forest's top 100 on notebook 6_03's split, 32 rare cases remain in 2,900. A random sample of 60 contains none of them 51.0% of the time (100: 32.3%; 200: 10.0%).
- imbalance_check.py output is saved in outputs/imbalance_check.txt: balanced logistic flags 1,030 of 3,000 and finds 27 of 45.
- cutoff_age_check.py: boosting, applicants labelled 1 wrongly given 0. Cut-off 0.5: under 25 21.7%, 50 and over 2.6%. Cut-off 0.81: 56.5% and 12.9% (589 and 801 applicants, one split).
- noise_check.py, 20 splits: with label noise, rare rate 1.50% falls to 0.94% after the forest's top 100 (17.6 found on average); noise off, 1.00% falls to 0.38% (18.9 of 30 found). A random 60 from the remainder finds none 56% of the time with noise and 79% without. This CORRECTS the earlier claim that ranking barely makes the remainder safer.

- sample_and_value_check.py, 20 splits: records needed for a 95% chance of at least one missed case in the 2,900 left: median 304 as generated (258 to 353), 691 with random labels off (524 to 1,009). Top 100 by risk finds 17.6 errors and 33% of error value (12% to 75%); risk x amount 9.6 and 45% (9% to 78%); amount only 1.5 and 35%. Amounts are invented and unrelated to risk.
- contract_transformer_check.py, version 3, 8 seeds, 3,000 invented training clauses, 1,000 per test, no unknown words. Familiar structures: transformer and word pairs both miss 0% of risky clauses, word counts 31%. Passive structure unseen in training: transformer and word pairs miss 100% in every seed, all with a score under 0.1, and wrongly flag 32.9% of safe clauses, which are the supplier's unlimited ones (parties reversed). Word counts miss 97.5%. With 300 passive clauses in the 3,000: transformer misses 5.2% (0% to 13%), word pairs 87.5%, word counts 41.2%.
  Versions 1 and 2 are withdrawn. In version 1 the passive words were missing from the vocabulary. In version 2 they appeared only in harmless clauses. Both made failure more likely by design.
- sample_baseline_check.py: records for a 95% chance of finding at least one rare case. As generated, 192 without ranking and 304 after the top 100 are removed. Random labels off, 284 and 691. With random labels off the top 100 by risk hold 69% of error value and risk x amount 75%.

## Added 22 December 2026: real data (real_fraud_check.py, real_fraud_curve.py)
- Data: ULB credit card fraud set (Dal Pozzolo et al., 2015), exact duplicates dropped. Trained on day 1 (144,236 payments, 272 frauds), tested on day 2 (139,490 payments, 201 frauds, 0.144%). Design fixed before running.
- Top 100 by forest risk: 94.8 frauds on average over five seeds, 31% of fraud value. Logistic 77 and 12%. Risk x amount 47 and 59%. Amount only 0 and 0%.
- Random sample for a 95% chance of at least one fraud: 2,063 with no ranking, about 3,900 after the top 100, about 12,000 after the top 500.
- This CORRECTS a conclusion from the artificial data, where the largest amounts held as much error value as the riskiest records. Those amounts were invented. On these real payments the largest held no fraud.
- Limits: card fraud is not accounting misstatement, the labels are known, features are anonymised, and there are only two days of data.
- disagreement_check.py: lists of 100 or 500 from two methods, a random 20 opened from each one-sided set, 20,000 draws for each of five seeds. Better method by value named: v logistic 100% and 81%, v largest amount 100% and 96%, v risk x amount 99% and 18% (percentages rounded). In the last case risk x amount's advantage rested on about 3.6 frauds among 379 payments. A draw finding nothing on either side counts as not naming the better method.
- A second random 100 finds no fraud 87% (largest amount), 91% (logistic), 93% (forest), 90% (risk x amount) of the time.
- Student notebook rerun on another library version: forest 88.47% v 88.44% saved, logistic identical, age pattern unchanged.
- disagreement_size_check.py (4,000 draws, five seeds). Better method by value named with 20 and 200 random payments a side, lists of 500: logistic 80% and 100%, largest amount 96% and 100%, risk x amount 18% and 92%. Against risk x amount, opening the largest 10 of 20 first gives 10%, and sampling in proportion to amount 6%. In seed 0 the five deciding frauds were 481 to 829 euros, ranked 264 to 337 of 378 by size. This CORRECTS the draft advice to open the largest disagreements first.
- disagreement_outcomes.py (20,000 draws, five seeds) separates wrong from blank. Lists of 500, 20 a side, by value: v logistic right 80.9%, wrong 2.5%, blank 16.6%; v largest amount 96.0%, 4.0%, 0.1%; v risk x amount 17.8%, 81.6%, 0.6%.
- Frauds the forest left that logistic regression's list held: 21.6 of 106 with lists of 100, 1 of 33 with lists of 500.
