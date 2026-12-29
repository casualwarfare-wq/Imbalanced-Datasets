import pandas as pd
from Imbalanced import imbalance, cost
import argparse
from sklearn.calibration import calibration_curve, CalibrationDisplay
import matplotlib.pyplot as plt
from sklearn.model_selection import TimeSeriesSplit
from sklearn.utils import resample
import numpy as np
from sklearn.metrics import average_precision_score
import subprocess
from pathlib import Path
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--test', type=int, default=0, help="Whether or not to turn on the test branch to compute cost instead.")
    parser.add_argument('--file_path', type=str,default="data/creditcard.csv", help="The path of the dataset")
    parser.add_argument('--splits', type=float, nargs=2, default=[0.6,0.8], help="The split percentiles on where to split the data.")
    parser.add_argument('--resamples', type=int, default=2000, help="How many times to resample when bootstraping the top 2 models.")
    parser.add_argument('--seed', type=int, default=42, help='The random state for the seed generator')
    parser.add_argument('--save_fig', type=str, default="", help='The file path to save the fig.')
    parser.add_argument('--out', type=str, default="", help="The file path the print the results in")
    args = parser.parse_args()
    csv_path = f'{Path(__file__).parent.parent}/{args.file_path}'
    data = pd.read_csv(csv_path)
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

    cost_config = {
        "fp_cost": 5,
        "min_cost": 50,
    }
    git_commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=".",
        capture_output=True,
        text=True,
    ).stdout.strip() or "unknown"
    split_counts = {
        "train": len(X_train),
        "validation": len(X_valid),
        "test": len(X_test),
    }
    
    if args.test == 0:
        results_file = open(args.out, "a") if args.out else None
        if results_file:
            print("Config:", file=results_file)
            print("Costs:", cost_config, file=results_file)
            print("Seed:", args.seed, file=results_file)
            print("Split counts:", split_counts, file=results_file)
            print("Git commit:", git_commit, file=results_file)
            print(file=results_file)
        valid_amount = X_valid["Amount"].to_numpy()
        no_re_preds = no_re.predict_proba(X_valid)
        over_re_preds = over_re.predict_proba(X_valid)
        smote_preds = smote.predict_proba(X_valid)
        tuned_no_re_preds = tuned_no_re.predict_proba(X_valid)
        tuned_over_re_preds = tuned_over_re.predict_proba(X_valid)
        tuned_smote_preds = tuned_smote.predict_proba(X_valid)
        per_trans_cali_no_re_preds = per_trans_cali_no_re.predict_proba(X_valid)
        y_valid_array = np.asarray(y_valid)
        valid_scores = {
            "No Resampling": no_re_preds[:, 1],
            "Random Oversampling": over_re_preds[:, 1],
            "SMOTE": smote_preds[:, 1],
            "Tuned No resampling": tuned_no_re_preds[:, 1],
            "Tuned Random Oversampling": tuned_over_re_preds[:, 1],
            "Tuned SMOTE": tuned_smote_preds[:, 1],
            "Calibrated Per Transaction No Resampling": per_trans_cali_no_re_preds[:, 1],
        }
        t = cost.cost_threshold(valid_amount, fp_cost=cost_config["fp_cost"], min_cost=cost_config["min_cost"])
        valid_costs = {
            "Flag Nothing": abs(cost.fraud_cost(y_valid, np.zeros(y_valid.shape[0], dtype=int), valid_amount, fp_cost=cost_config["fp_cost"], min_cost=cost_config["min_cost"])),
            "Flag Everything": abs(cost.fraud_cost(y_valid, np.ones(y_valid.shape[0], dtype=int), valid_amount, fp_cost=cost_config["fp_cost"], min_cost=cost_config["min_cost"])),
            "No Resampling": cost.total_cost(y_valid, no_re_preds[:,1], valid_amount, 0.5, fp_cost=cost_config["fp_cost"], min_cost=cost_config["min_cost"]),
            "Random Oversampling": cost.total_cost(y_valid, over_re_preds[:,1], valid_amount, 0.5, fp_cost=cost_config["fp_cost"], min_cost=cost_config["min_cost"]),
            "SMOTE": cost.total_cost(y_valid, smote_preds[:,1], valid_amount, 0.5, fp_cost=cost_config["fp_cost"], min_cost=cost_config["min_cost"]),
            "Tuned No resampling": cost.total_cost(y_valid, tuned_no_re_preds[:,1], valid_amount, tuned_no_re.best_threshold_, fp_cost=cost_config["fp_cost"], min_cost=cost_config["min_cost"]),
            "Tuned Random Oversampling": cost.total_cost(y_valid, tuned_over_re_preds[:,1], valid_amount, tuned_over_re.best_threshold_, fp_cost=cost_config["fp_cost"], min_cost=cost_config["min_cost"]),
            "Tuned SMOTE": cost.total_cost(y_valid, tuned_smote_preds[:,1], valid_amount, tuned_smote.best_threshold_, fp_cost=cost_config["fp_cost"], min_cost=cost_config["min_cost"]),
            "Per Transaction No resampling": cost.total_cost(y_valid, no_re_preds[:,1], valid_amount, t, fp_cost=cost_config["fp_cost"], min_cost=cost_config["min_cost"]),
            "Calibrated Per Transaction No Resampling": cost.total_cost(y_valid, per_trans_cali_no_re_preds[:,1], valid_amount, t, fp_cost=cost_config["fp_cost"], min_cost=cost_config["min_cost"]),
        }
        for model_name, model_cost in valid_costs.items():
            print(model_name + " cost:", model_cost)
        if results_file:
            print("Costs by model:", file=results_file)
            print(pd.DataFrame(valid_costs.items(), columns=["Model", "Cost"]).to_string(index=False), file=results_file)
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
            l1_resamples.append(abs(cost.total_cost(y_boot, tnore_repreds[:,1], X_boot["Amount"], tuned_no_re.best_threshold_, fp_cost=cost_config["fp_cost"], min_cost=cost_config["min_cost"])))
            l2_resamples.append(abs(cost.total_cost(y_boot, tsmote_repreds[:,1], X_boot["Amount"], tuned_smote.best_threshold_, fp_cost=cost_config["fp_cost"], min_cost=cost_config["min_cost"])))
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
        if results_file:
            print("Interval:", con_interval[0], "-", con_interval[1], file=results_file)
        curve = calibration_curve(y_valid,no_re_preds[:,1], pos_label=1, n_bins=10)
        bin_edges = np.linspace(0, 1, 11)
        non_calibrated_counts = np.histogram(no_re_preds[:, 1], bins=bin_edges)[0]
        calibrated_counts = np.histogram(per_trans_cali_no_re_preds[:, 1], bins=bin_edges)[0]
        print("Non-calibrated calibration bin row counts:")
        for bin_number in range(10):
            print(
                "[{:.1f}, {:.1f}]".format(bin_edges[bin_number], bin_edges[bin_number + 1]),
                "|",
                non_calibrated_counts[bin_number],
            )
        print("Calibrated calibration bin row counts:")
        for bin_number in range(10):
            print(
                "[{:.1f}, {:.1f}]".format(bin_edges[bin_number], bin_edges[bin_number + 1]),
                "|",
                calibrated_counts[bin_number],
            )
        if results_file:
            print("Non-calibrated calibration bin row counts:", file=results_file)
            for bin_number in range(10):
                print(
                    "[{:.1f}, {:.1f}]".format(bin_edges[bin_number], bin_edges[bin_number + 1]),
                    "|",
                    non_calibrated_counts[bin_number],
                    file=results_file,
                )
            print("Calibrated calibration bin row counts:", file=results_file)
            for bin_number in range(10):
                print(
                    "[{:.1f}, {:.1f}]".format(bin_edges[bin_number], bin_edges[bin_number + 1]),
                    "|",
                    calibrated_counts[bin_number],
                    file=results_file,
                )
            results_file.close()
        cali = calibration_curve(y_valid,per_trans_cali_no_re_preds[:,1], pos_label=1,n_bins=10)

        fig, axs = plt.subplots(1,3,figsize=(18,8))
        axs[0].hist(no_re_dist, label="Tuned No resampling PR AUC", alpha=0.6)
        axs[0].hist(smote_dist, label="Tuned SMOTE PR AUC", alpha=0.6)
        axs[0].set_ylabel("PR AUC Density")
        axs[0].set_xlabel("PR AUC Score")
        axs[0].set_title("Tuned No resampling vs. Tuned SMOTE PR-AUC Distrubution")
        axs[0].grid(True)
        CalibrationDisplay(curve[0], curve[1],no_re_preds[:,1],name="Non-Calibrated Per Transaction No Resampling", pos_label=1).plot(ax=axs[1])
        axs[1].grid(True)
        CalibrationDisplay(cali[0],cali[1], per_trans_cali_no_re_preds,name="Calibrated Per Transaction No Resampling", pos_label=1).plot(ax=axs[2])
        axs[2].grid(True)
        axs[2].legend()
        axs[0].legend()
        axs[1].legend()
        axs[1].set_title("Per Transaction Non-Calibrated No Resampling Model Reliability Curve")
        axs[2].set_title("Per Transaction Calibrated No Resampling Model Reliability Curve")
        fig.tight_layout()
        if args.save_fig:
            fig.savefig(args.save_fig)
        else:
            plt.show()

    else: 
        results_file = open(args.out, "w") if args.out else None
        if results_file:
            print("Config:", file=results_file)
            print("Costs:", cost_config, file=results_file)
            print("Seed:", args.seed, file=results_file)
            print("Split counts:", split_counts, file=results_file)
            print("Git commit:", git_commit, file=results_file)
            print(file=results_file)
        test_amount = X_test["Amount"].to_numpy()
        t = cost.cost_threshold(test_amount, fp_cost=cost_config["fp_cost"], min_cost=cost_config["min_cost"])
        no_re_preds = no_re.predict_proba(X_test)
        over_re_preds = over_re.predict_proba(X_test)
        smote_preds = smote.predict_proba(X_test)
        tuned_no_re_preds = tuned_no_re.predict_proba(X_test)
        tuned_over_re_preds = tuned_over_re.predict_proba(X_test)
        tuned_smote_preds = tuned_smote.predict_proba(X_test)
        per_trans_cali_no_re_preds = per_trans_cali_no_re.predict_proba(X_test)
        test_costs = {
            "Flag Nothing": abs(cost.fraud_cost(y_test, np.zeros(y_test.shape[0], dtype=int), test_amount, fp_cost=cost_config["fp_cost"], min_cost=cost_config["min_cost"])),
            "Flag Everything": abs(cost.fraud_cost(y_test, np.ones(y_test.shape[0], dtype=int), test_amount, fp_cost=cost_config["fp_cost"], min_cost=cost_config["min_cost"])),
            "No Resampling": cost.total_cost(y_test, no_re_preds[:,1], test_amount, 0.5, fp_cost=cost_config["fp_cost"], min_cost=cost_config["min_cost"]),
            "Random Oversampling": cost.total_cost(y_test, over_re_preds[:,1], test_amount, 0.5, fp_cost=cost_config["fp_cost"], min_cost=cost_config["min_cost"]),
            "SMOTE": cost.total_cost(y_test, smote_preds[:,1], test_amount, 0.5, fp_cost=cost_config["fp_cost"], min_cost=cost_config["min_cost"]),
            "Tuned No resampling": cost.total_cost(y_test, tuned_no_re_preds[:,1], test_amount, tuned_no_re.best_threshold_, fp_cost=cost_config["fp_cost"], min_cost=cost_config["min_cost"]),
            "Tuned Random Oversampling": cost.total_cost(y_test, tuned_over_re_preds[:,1], test_amount, tuned_over_re.best_threshold_, fp_cost=cost_config["fp_cost"], min_cost=cost_config["min_cost"]),
            "Tuned SMOTE": cost.total_cost(y_test, tuned_smote_preds[:,1], test_amount, tuned_smote.best_threshold_, fp_cost=cost_config["fp_cost"], min_cost=cost_config["min_cost"]),
            "Per Transaction No resampling": cost.total_cost(y_test, no_re_preds[:,1], test_amount, t, fp_cost=cost_config["fp_cost"], min_cost=cost_config["min_cost"]),
            "Calibrated Per Transaction No Resampling": cost.total_cost(y_test, per_trans_cali_no_re_preds[:,1], test_amount, t, fp_cost=cost_config["fp_cost"], min_cost=cost_config["min_cost"]),
        }
        for model_name, model_cost in test_costs.items():
            print(model_name + " cost:", model_cost)
        if results_file:
            print("Costs by model:", file=results_file)
            print(pd.DataFrame(test_costs.items(), columns=["Model", "Cost"]).to_string(index=False), file=results_file)
            results_file.close()
 