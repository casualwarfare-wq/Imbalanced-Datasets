import pandas as pd
from Imbalanced import imbalance, cost
import argparse
from sklearn.calibration import calibration_curve, CalibrationDisplay
import matplotlib.pyplot as plt
from sklearn.model_selection import TimeSeriesSplit
from sklearn.utils import resample
import numpy as np
from sklearn.metrics import average_precision_score
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--test', type=int, default=0, help="Whether or not to turn on the test branch to compute cost instead.")
    parser.add_argument('--file_path', type=str, help="The path of the dataset")
    parser.add_argument('--splits', type=float, nargs=2, default=[0.6,0.8], help="The split percentiles on where to split the data.")
    parser.add_argument('--resamples', type=int, default=2000, help="How many times to resample when bootstraping the top 2 models.")
    parser.add_argument('--seed', type=int, default=42, help='The random state for the seed generator')
    args = parser.parse_args()
    data = pd.read_csv(args.file_path)
    X = data.copy()
    y = X.pop("Class")
    X_train, y_train, X_valid, y_valid, X_test, y_test = imbalance.time_split(
        X, y, args.splits, "Time"
    )
    X_train = X_train.drop(columns="Time")
    X_valid = X_valid.drop(columns="Time")
    X_test = X_test.drop(columns="Time")
    train_amount = X_train["Amount"].to_numpy()

    cv = TimeSeriesSplit()
    
    model = imbalance.models()
    no_re = model['no_resampling']
    over_re = model['random_oversampling']
    smote = model['smote']
    no_re.fit(X_train, y_train)
    over_re.fit(X_train, y_train)
    smote.fit(X_train, y_train)

    tuned_no_re = imbalance.thresholdtuner(no_re, cv=cv)
    tuned_over_re = imbalance.thresholdtuner(over_re, cv=cv)
    tuned_smote = imbalance.thresholdtuner(smote, cv=cv)
    tuned_no_re.fit(X_train,y_train, amount=train_amount)
    tuned_over_re.fit(X_train, y_train, amount=train_amount)
    tuned_smote.fit(X_train, y_train,amount=train_amount)

    per_trans_cali_no_re = imbalance.calibrate(no_re,cv=cv)
    per_trans_cali_no_re.fit(X_train, y_train)
    
    if args.test == 0:
        valid_amount = X_valid["Amount"].to_numpy()
        no_re_preds = no_re.predict_proba(X_valid)
        over_re_preds = over_re.predict_proba(X_valid)
        smote_preds = smote.predict_proba(X_valid)
        tuned_no_re_preds = tuned_no_re.predict_proba(X_valid)
        tuned_over_re_preds = tuned_over_re.predict_proba(X_valid)
        tuned_smote_preds = tuned_smote.predict_proba(X_valid)
        per_trans_cali_no_re_preds = per_trans_cali_no_re.predict_proba(X_valid)
        t = cost.cost_threshold(valid_amount)
        print("No Resampling cost:",cost.total_cost(y_valid, no_re_preds[:,1], valid_amount, 0.5) )
        print("Random Oversampling cost:", cost.total_cost(y_valid, over_re_preds[:,1], valid_amount, 0.5))
        print("SMOTE cost: ", cost.total_cost(y_valid, smote_preds[:,1], valid_amount, 0.5))
        print("Tuned No resampling cost: ", cost.total_cost(y_valid, tuned_no_re_preds[:,1], valid_amount, tuned_no_re.best_threshold_))
        print("Tuned Random Oversampling cost: ", cost.total_cost(y_valid, tuned_over_re_preds[:,1], valid_amount, tuned_over_re.best_threshold_))
        print("Tuned SMOTE cost: ", cost.total_cost(y_valid, tuned_smote_preds[:,1], valid_amount, tuned_smote.best_threshold_))
        print("Per Transaction No resampling cost: ", cost.total_cost(y_valid, no_re_preds[:,1], valid_amount, t))
        print("Calibrated Per Transaction No Resampling cost",cost.total_cost(y_valid,per_trans_cali_no_re_preds[:,1],valid_amount,t)) 
        l1_resamples = []
        l2_resamples = []
        gene = np.random.SeedSequence(args.seed)
        rng = gene.spawn(1)[0]
        seeds = rng.generate_state(args.resamples)
        no_re_dist = []
        smote_dist = []
        for s in seeds:
            X_boot, y_boot = resample(X_valid, y_valid,replace=True, n_samples=y_valid.shape[0], random_state=s)
            tsmote_repreds = tuned_smote.predict_proba(X_boot)
            tnore_repreds = tuned_no_re.predict_proba(X_boot)
            l1_resamples.append(abs(cost.total_cost(y_boot, tnore_repreds[:,1], X_boot["Amount"], tuned_no_re.best_threshold_)))
            l2_resamples.append(abs(cost.total_cost(y_boot, tsmote_repreds[:,1], X_boot["Amount"], tuned_smote.best_threshold_)))
            no_re_dist.append(average_precision_score(y_boot, tnore_repreds[:,1]))
            smote_dist.append(average_precision_score(y_boot, tsmote_repreds[:,1]))

        l1_resamples = np.array(l1_resamples)
        l2_resamples = np.array(l2_resamples)
        d = l1_resamples-l2_resamples
        order = np.argsort(d)
        sorted_d = d[order]
        p = np.percentile(d, [2.5,97.5], method='nearest')
        pos = np.searchsorted(sorted_d, p)
        con_interval = d[order[pos]]
        print("Interval:", con_interval[0],"-",con_interval[1])
        curve = calibration_curve(y_valid,per_trans_cali_no_re_preds[:,1], pos_label='Fraudulent', n_bins=10)
        fig, axs = plt.subplots(1,2,figsize=(12,8))
        axs[0].hist(no_re_dist, label="Tuned No resampling PR AUC", alpha=0.6)
        axs[0].hist(smote_dist, label="Tuned SMOTE PR AUC", alpha=0.6)
        axs[0].set_ylabel("PR AUC Density")
        axs[0].set_xlabel("PR AUC Score")
        axs[0].set_title("Tuned No resampling vs. Tuned SMOTE PR-AUC Distrubution")
        axs[0].grid(True)
        CalibrationDisplay(curve[0], curve[1],per_trans_cali_no_re_preds[:,1],name="Calibrated Per Transaction No Resampling", pos_label="Fraudulent").plot(ax=axs[1])
        axs[1].grid(True)
        axs[0].legend()
        axs[1].legend()
        fig.tight_layout()
        plt.show()
    else: 
        test_amount = X_test["Amount"].to_numpy()
        t = cost.cost_threshold(test_amount)
        no_re_preds = no_re.predict_proba(X_test)
        over_re_preds = over_re.predict_proba(X_test)
        smote_preds = smote.predict_proba(X_test)
        tuned_no_re_preds = tuned_no_re.predict_proba(X_test)
        tuned_over_re_preds = tuned_over_re.predict_proba(X_test)
        tuned_smote_preds = tuned_smote.predict_proba(X_test)
        per_trans_cali_no_re_preds = per_trans_cali_no_re.predict_proba(X_test)
        print("No Resampling cost:", cost.total_cost(y_test, no_re_preds[:,1], test_amount, 0.5))
        print("Random Oversampling cost:", cost.total_cost(y_test, over_re_preds[:,1], test_amount, 0.5))
        print("SMOTE cost: ", cost.total_cost(y_test, smote_preds[:,1], test_amount, 0.5))
        print("Tuned No resampling cost: ", cost.total_cost(y_test, tuned_no_re_preds[:,1], test_amount, tuned_no_re.best_threshold_))
        print("Tuned Random Oversampling cost: ", cost.total_cost(y_test, tuned_over_re_preds[:,1], test_amount, tuned_over_re.best_threshold_))
        print("Tuned SMOTE cost: ", cost.total_cost(y_test, tuned_smote_preds[:,1], test_amount, tuned_smote.best_threshold_))
        print("Per Transaction No resampling cost: ", cost.total_cost(y_test, no_re_preds[:,1], test_amount, t))
        print("Calibrated Per Transaction No Resampling cost:", cost.total_cost(y_test,per_trans_cali_no_re_preds[:,1],test_amount,t))
