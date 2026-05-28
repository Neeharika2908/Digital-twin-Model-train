import os
import numpy as np
import pandas as pd

from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score
)

from collections import deque


# =========================================================
# HYBRID ADAPTIVE THRESHOLD
# =========================================================

def compute_hybrid_threshold(scores, k=1.5):

    """
    Hybrid Threshold:
        - Quartile Deviation Lower Bound
        - Percentile Threshold

    Lower Isolation Forest score = more anomalous
    """

    Q1 = np.percentile(scores, 25)
    Q3 = np.percentile(scores, 75)

    # Quartile Deviation
    QD = (Q3 - Q1) / 2

    # QD lower bound
    qd_threshold = Q1 - (k * QD)

    # Percentile threshold
    percentile_threshold = np.percentile(scores, 10)

    # Hybrid threshold
    threshold = min(qd_threshold, percentile_threshold)

    return threshold, Q1, Q3, QD


# =========================================================
# DYNAMIC ISOLATION FOREST
# =========================================================

class DynamicIsolationForest:

    def __init__(
        self,
        window_size=1000,
        n_estimators=50,
        k=1.5,
        contamination=0.1,
        retrain_interval=2000,
        random_state=42
    ):

        self.window_size = window_size
        self.n_estimators = n_estimators
        self.k = k
        self.contamination = contamination
        self.retrain_interval = retrain_interval
        self.random_state = random_state

        self.window = deque(maxlen=window_size)

        self.model = None

        self.threshold = None

        self.results = []

        self.counter = 0


    # =====================================================
    # RETRAIN MODEL
    # =====================================================

    def retrain_model(self):

        X_window = np.array(self.window)

        self.model = IsolationForest(
            n_estimators=self.n_estimators,
            contamination=self.contamination,
            random_state=self.random_state,
            n_jobs=-1
        )

        self.model.fit(X_window)

        # ==============================================
        # LIGHTWEIGHT THRESHOLD COMPUTATION
        # ==============================================

        sampled_window = X_window

        if len(X_window) > 3000:

            idx = np.random.choice(
                len(X_window),
                3000,
                replace=False
            )

            sampled_window = X_window[idx]

        scores = self.model.decision_function(
            sampled_window
        )

        # ==============================================
        # HYBRID THRESHOLD
        # ==============================================

        self.threshold, Q1, Q3, QD = compute_hybrid_threshold(
            scores,
            self.k
        )

        print("\n" + "=" * 60)
        print("MODEL RETRAINED")
        print("=" * 60)

        print(f"Window Size : {len(X_window)}")
        print(f"Q1          : {Q1:.6f}")
        print(f"Q3          : {Q3:.6f}")
        print(f"QD          : {QD:.6f}")
        print(f"Threshold   : {self.threshold:.6f}")
        print(f"Method      : Hybrid QD + Percentile")

        print("=" * 60)


    # =====================================================
    # ADD SAMPLE
    # =====================================================

    def add_sample(self, sample, label=None):

        self.window.append(sample)

        self.counter += 1

        # Wait until window fills
        if len(self.window) < self.window_size:
            return None

        # Initial training
        if self.model is None:

            self.retrain_model()

        # Periodic retraining
        elif self.counter % self.retrain_interval == 0:

            self.retrain_model()

        # ==============================================
        # COMPUTE ANOMALY SCORE
        # ==============================================

        score = self.model.decision_function(
            [sample]
        )[0]

        # ==============================================
        # PREDICTION
        # ==============================================

        prediction = 1 if score < self.threshold else 0

        # ==============================================
        # ADAPTIVE RISK LEVEL
        # ==============================================

        margin = abs(self.threshold) * 0.3

        if score < self.threshold:

            risk = "HIGH"

        elif score < (self.threshold + margin):

            risk = "MEDIUM"

        else:

            risk = "LOW"

        # ==============================================
        # STORE RESULTS
        # ==============================================

        self.results.append({

            "score": float(score),

            "threshold": float(self.threshold),

            "prediction": int(prediction),

            "risk_level": risk,

            "true_label": label

        })

        return prediction


    # =====================================================
    # BATCH PREDICTION
    # =====================================================

    def predict_batch(self, X, labels=None):

        predictions = []

        X = np.array(X)

        for i, sample in enumerate(X):

            label = labels[i] if labels is not None else None

            pred = self.add_sample(
                sample,
                label
            )

            predictions.append(pred)

        return predictions


    # =====================================================
    # RESULTS DATAFRAME
    # =====================================================

    def get_results_df(self):

        return pd.DataFrame(self.results)


    # =====================================================
    # EVALUATION
    # =====================================================

    def evaluate(self):

        df = self.get_results_df()

        if df.empty:

            print("No results available.")
            return

        if "true_label" not in df.columns:

            print("True labels not found.")
            return

        df = df.dropna(subset=["true_label"])

        if len(df) == 0:

            print("No labelled results available.")
            return

        y_true = df["true_label"].astype(int)

        y_pred = df["prediction"].astype(int)

        print("\n" + "=" * 60)
        print("MODEL EVALUATION")
        print("=" * 60)

        accuracy = accuracy_score(
            y_true,
            y_pred
        )

        print(f"\nAccuracy : {accuracy:.4f}")

        print("\nClassification Report:\n")

        print(
            classification_report(
                y_true,
                y_pred,
                target_names=[
                    "Normal",
                    "Attack"
                ],
                digits=4,
                zero_division=0
            )
        )

        print("\nConfusion Matrix:\n")

        cm = confusion_matrix(
            y_true,
            y_pred
        )

        print("                 Normal    Attack")

        print(
            f"Normal       {cm[0,0]:8d}  {cm[0,1]:8d}"
        )

        print(
            f"Attack       {cm[1,0]:8d}  {cm[1,1]:8d}"
        )

        tn, fp, fn, tp = cm.ravel()

        print("\nDetailed Metrics:\n")

        print(f"True Negatives : {tn}")

        print(f"False Positives: {fp}")

        print(f"False Negatives: {fn}")

        print(f"True Positives : {tp}")

        specificity = tn / (tn + fp)

        sensitivity = tp / (tp + fn)

        precision = tp / (tp + fp)

        print(f"\nSpecificity : {specificity:.4f}")

        print(f"Sensitivity : {sensitivity:.4f}")

        print(f"Precision   : {precision:.4f}")

        print("=" * 60)


    # =====================================================
    # SAVE RESULTS
    # =====================================================

    def save_results(
        self,
        path="logs/dynamic_iforest_results.csv"
    ):

        directory = os.path.dirname(path)

        if directory:

            os.makedirs(
                directory,
                exist_ok=True
            )

        df = self.get_results_df()

        df.to_csv(
            path,
            index=False
        )

        print(f"\nResults saved to: {path}")


# =========================================================
# EXAMPLE TEST
# =========================================================

if __name__ == "__main__":

    np.random.seed(42)

    # =====================================================
    # NORMAL DATA
    # =====================================================

    normal_data = np.random.normal(
        loc=0,
        scale=1,
        size=(1500, 10)
    )

    # =====================================================
    # ATTACK DATA
    # =====================================================

    attack_data = np.random.normal(
        loc=5,
        scale=0.5,
        size=(200, 10)
    )

    # =====================================================
    # COMBINE
    # =====================================================

    X = np.vstack([
        normal_data,
        attack_data
    ])

    y = np.array(
        [0] * 1500 +
        [1] * 200
    )

    # Shuffle
    indices = np.random.permutation(
        len(X)
    )

    X = X[indices]

    y = y[indices]

    # =====================================================
    # INITIALIZE MODEL
    # =====================================================

    dif = DynamicIsolationForest(

        window_size=500,

        n_estimators=50,

        k=1.5,

        contamination=0.1,

        retrain_interval=500,

        random_state=42
    )

    # =====================================================
    # RUN DETECTION
    # =====================================================

    dif.predict_batch(
        X,
        labels=y
    )

    # =====================================================
    # EVALUATE
    # =====================================================

    dif.evaluate()

    # =====================================================
    # SAVE RESULTS
    # =====================================================

    results_df = dif.get_results_df()

    print("\nFirst 5 Results:\n")

    print(results_df.head())

    dif.save_results()