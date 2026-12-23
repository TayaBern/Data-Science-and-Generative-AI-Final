# Would I trust this model?

Eighteen short experiments that take common machine learning results and ask the question an auditor would: is this output good enough to rely on?

They cover fraud detection, lending, contract reading and small neural networks. Three findings stand out:

- **98.5% accuracy can mean nothing.** When 45 of 3,000 records are rare, a model that finds none of them scores the same.
- **Ranking real card payments by risk works far better than checking the largest.** Out of 139,490 payments, the 100 riskiest held about 95 of 201 frauds. The 100 largest held none.
- **A cut-off chosen on cost can hit one group harder.** Wrong loan refusals for under-25s rose from 22% to 57%.

## What each check shows
| Script | Question | Finding |
|---|---|---|
| `imbalance_check.py` | Is 98.5% accuracy good when 45 of 3,000 records are rare? | No. Calling everything normal scores the same and finds none. |
| `repeated_split_check.py` | Was the forest's lead over logistic regression luck? | It led in 20 of 20 random splits of the same data. |
| `residual_sample_check.py` | Is a random sample of the unflagged records enough? | A sample of 60 misses all 32 remaining cases about half the time. |
| `noise_check.py` | Does random label noise explain the missed cases? | Partly. Without it, the ranking makes the remaining records much safer. |
| `sample_and_value_check.py`, `sample_baseline_check.py` | How big must the follow-up sample be, and does ranking find the money? | Ranking raises the sample needed from about 190 to 300. The top 100 by risk hold 33% of error value, or 69% without random labels (amounts are invented). |
| `real_fraud_check.py`, `real_fraud_curve.py` | Do the ranking results hold on real transactions? | Partly. On 139,490 real card payments the 100 riskiest held about 95 of 201 frauds and the 100 largest held none, which overturns the result with invented amounts. The better the ranking, the larger the sample needed to check what is left (about 2,060 to 12,000). |
| `disagreement_check.py` | Can opening only the items two methods disagree on show which is better? | Usually. Forty payments named the better method by value at least 99% of the time with lists of 100. With lists of 500 it failed against risk x amount (18%), because the value sat in about four payments. |
| `disagreement_size_check.py` | How many disputed items must be opened, and does taking the largest first help? | 200 a side fixed the worst case (92%). Taking the largest first made it worse (10%). |
| `disagreement_outcomes.py` | When the disagreement test fails, is it blank or wrong? | Both. Against logistic it is mostly blank (17%). Against risk x amount it names the wrong method 82% of the time. |
| `contract_transformer_check.py` | Does a small transformer still read contract clauses when the sentence structure changes? | No. It missed every risky passive clause and read the parties back to front, as did a word-pair model. After 300 passive examples it missed 5% and the word pairs 88%. Run with 0 and then 300 as the argument. |
| `dnn_check.py` | Does the small neural network beat a simple baseline? | Not after 100 rounds. After 1,000 it matches linear regression. |
| `notebook_801_check.py` | Why does notebook 8.01 always print "positive"? | It takes the highest of a single output. |
| `leakage_check.py` | How much does preparing data before the split matter? | Almost nothing for scaling, a great deal for SMOTE. |
| `loan_check.py`, `extra_checks.py` | Which loan model is best, and at what cut-off? | Boosting scores highest. The best cut-off depends on what each error costs. |
| `cutoff_age_check.py` | Does a cost-based cut-off affect age groups differently? | Yes. Wrong refusals of under-25s rise from 22% to 57%. |

Full figures and limits are in `RESULTS.md`, and saved runs are in `outputs/`.

## Running it
1. `pip install -r requirements.txt`
2. The loan scripts need `loan_data.csv` from the teaching notebooks credited below, which is not included. Place it at `materials/ds/loan_data.csv`. Without it, the other scripts still run.
3. `notebook_801_check.py` needs the teaching notebooks: clone them into `materials/module_repo`.
4. The two `real_fraud` scripts and the three `disagreement` scripts need `creditcard.csv` (Dal Pozzolo et al., 2015), about 150 MB and not included: https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv. Pass its path as the argument.
5. Run each script from the `checks` folder, for example `python imbalance_check.py`.

## Limits
- Several datasets are artificial, so the results show how methods behave, not how real ledgers or lenders behave.
- The loan test set was used in more than one check, so those test figures are illustrative.
- The notebook never defines `loan_status`. Reading status 1 as "approved" is an inference.
- The full BERT model in notebook 8.01 was not trained.

## Credits
- Code written with Claude Code.
- Several experiments build on teaching notebooks by M. Mortenson: https://github.com/MJMortensonWarwick/IB2AD0_Data_Science_GenerativeAI
- Card payment data: Dal Pozzolo et al. (2015).
