import sys
import os

sys.path.append(
    os.path.abspath(
        os.path.join(os.path.dirname(__file__), '..')
    )
)



import pandas as pd
import random

from anomaly_detection.dynamic_iforest import DynamicIsolationForest


# =========================================
# LOAD DATASET
# =========================================

df = pd.read_csv(
    "datasets/UNSW_NB15_cleaned.csv"
)

# Lightweight real-time simulation
df = df.sample(10000, random_state=42)

# Labels
y = df["label"]

# Features
X = df.drop(columns=["label"])

X = X.select_dtypes(include=['number'])

X = X.values
y = y.values


# =========================================
# NETWORK NODES
# =========================================

nodes = [
    "PC1",
    "PC2",
    "PC3",
    "IoT1",
    "IoT2",
    "Server"
]


# =========================================
# INITIALIZE MODEL
# =========================================

model = DynamicIsolationForest(
    window_size=1000,
    n_estimators=100,
    contamination=0.1,
    retrain_interval=100,
    k=1.5
)


# =========================================
# NODE STATUS STORAGE
# =========================================

node_status = {}

for node in nodes:

    node_status[node] = {
        "risk": "LOW",
        "anomaly_score": 0
    }


# =========================================
# RUN DETECTION
# =========================================

for sample, label in zip(X, y):

    # Randomly assign traffic to node
    node = random.choice(nodes)

    # Add sample
    model.add_sample(sample, label)

    # Skip until model starts
    if model.model is None:
        continue

    score = model.model.decision_function([sample])[0]

    # Determine node risk
    if score < model.threshold:

        risk = "HIGH"

    elif score < (model.threshold + 0.05):

        risk = "MEDIUM"

    else:

        risk = "LOW"

    # Update node status
    node_status[node] = {
        "risk": risk,
        "anomaly_score": float(score)
    }


# =========================================
# SAVE NODE STATUS
# =========================================

status_df = pd.DataFrame(node_status).T

status_df.to_csv(
    "logs/live_node_status.csv"
)

print("\nLive node status saved!")