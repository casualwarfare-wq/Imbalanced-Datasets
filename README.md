## Test Set Costs:
Costs by model:
                                   Model      Cost
                            Flag Nothing  10075.20
                         Flag Everything 284435.00
                           No Resampling   4567.74
                     Random Oversampling   4808.74
                                   SMOTE   2956.35
                     Tuned No resampling   3171.35
               Tuned Random Oversampling   3163.61
                             Tuned SMOTE   2936.35
           Per Transaction No resampling   4386.35
Calibrated Per Transaction No Resampling   8021.35

These were the final results for cost from the test set with the 2 Baselines.

## Validation Set Costs

Costs by model:
                                   Model      Cost
                            Flag Nothing  13547.47
                         Flag Everything 284500.00
                           No Resampling   6195.18
                     Random Oversampling   5269.87
                                   SMOTE   4905.28
                     Tuned No resampling   4252.07
               Tuned Random Oversampling   4885.28
                             Tuned SMOTE   4885.28
           Per Transaction No resampling   6387.07
Calibrated Per Transaction No Resampling   9530.55

D(Cost(Tuned No Resampling)-Cost(Tuned SMOTE)) 95% Confidence Interval: -2279.63, 225.0
The first 2 rows are the 2 baselines which every model must beat. Tuned Random Oversampling and Tuned SMOTE use different models but there costs just happen to conincide. 

## Ship Decision
Only ship the Tuned SMOTE model when the lower bound of the interval is above X (7 units per 1000 transactions) otherwise ship Tuned No resampling model. 7 units per 1000 transactions is about 10% of the Tuned No resampling cost so Tuned SMOTE needs to be that much lower than Tuned No Resampling to make it worthwhile to ship it.

If the PR-AUC is below a threshold of around 0.7 (relative to the scores I got from validation for the models) then that would reverse my decsision so it would trigger a retrain and recomparison for both models.
### Fit Times
(using n_jobs = -1 with 14 cores and 20 logical threads)
Tuned No Resampling = 37.1 sec
Tuned SMOTE = 1 min 11.5 sec

## Policy
If the PR AUC is below a threshold of 0.7 then training window would slide forward in time then retrain and recompare the models (currently can't do this due to the dataset covering only 2 days for fraud data). A sliding window is better than an expanding window becaause model retraining time would get longer with new data coming in but, for a sliding window the retraining time would be the same just with new data. The new model must best the threshold of 0.7 for PR AUC on a validation set that comes after the new training set. The validation set should be be after the training set. Since the trigger needs Fraud Labels which come later an immediate signal would be a score distrubution with a threshold in a range between 0.7 to 0.95 (around 0.95 was the highest I've found from the bootstrap Interval).


## Calibration Finding
After moving calibration from the validation split to out of fold training predictions, the cost went from 7022.58 to 9530.55. The curves show the uncalibrated curve somewhat keeping up with the perfectly calibrated line. The calibrated curve underestiamtes the probabilty frauds so its curve dosen't go path 0.3. This shows that calibration did make the model worse. Why the calibrator squashes these scores is untested.


## Reproducibility

Run all commands from the repository root.

### Seeds

- Primary CLI seed: `42` (`--seed 42`)
- Random forest, random oversampler, SMOTE, and threshold-tuner seed: `42`
- Bootstrap resamples: `2000` (`--resamples 2000`)

The validation bootstrap uses the seeded `SeedSequence(42)` to generate the resample seeds.

### Data Split

The split percentiles are `0.6` and `0.8`, producing:

| Split | Rows | Fraud rows |
|---|---:|---:|
| Train | 170,888 | 360 |
| Validation | 56,957 | 57 |
| Test | 56,962 | 75 |

The splits are in time order using the `Time` column. Rows after the first split form the validation and test portions.

### Cost Configuration

- False-positive cost (`fp_cost`): `5`
- Minimum missed-fraud cost (`min_cost`): `50`

### Commands

Validation branch:

python src/run.py --file_path data/creditcard.csv --splits 0.6 0.8 --resamples 2000 --seed 42 --test 0 --out validation_results.txt --save_fig validation_results.png

Test branch:

python src/run.py --file_path data/creditcard.csv --splits 0.6 0.8 --resamples 2000 --seed 42 --test 1 --out test_results.txt 


Dataset: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
