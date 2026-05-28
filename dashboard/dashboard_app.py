import sys
import os

sys.path.append(
    os.path.abspath(
        os.path.join(os.path.dirname(__file__), '..')
    )
)

import streamlit as st
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt

from digital_twin.network_topology import create_network


# =========================================
# PAGE CONFIG
# =========================================

st.set_page_config(
    page_title="Cybersecurity Digital Twin",
    layout="wide"
)

st.title("AI-Based Cybersecurity Digital Twin")


# =========================================
# LOAD REAL NODE STATUS
# =========================================

alerts = pd.read_csv("logs/live_node_status.csv")

# If the CSV already has the correct columns, do not reset index.
# Keep only the columns needed by the dashboard.
expected_cols = ["Node", "Risk", "Anomaly Score"]

if all(col in alerts.columns for col in expected_cols):
    alerts = alerts[expected_cols]
else:
    # Fallback: use the first 3 columns and rename safely
    alerts = alerts.iloc[:, :3].copy()
    alerts.columns = expected_cols

# Optional cleanup
alerts["Node"] = alerts["Node"].astype(str)
alerts["Risk"] = alerts["Risk"].astype(str).str.upper()


# =========================================
# CREATE NETWORK
# =========================================

G = create_network()

fig, ax = plt.subplots(figsize=(10, 7))
pos = nx.spring_layout(G, seed=42)


# =========================================
# NODE COLORS BASED ON RISK
# =========================================

color_map = []

for node in G.nodes():
    if node in alerts["Node"].values:
        risk = alerts.loc[alerts["Node"] == node, "Risk"].values[0]

        if risk == "HIGH":
            color_map.append("red")
        elif risk == "MEDIUM":
            color_map.append("orange")
        else:
            color_map.append("green")
    else:
        color_map.append("green")


# =========================================
# DRAW NETWORK
# =========================================

nx.draw(
    G,
    pos,
    with_labels=True,
    node_size=3000,
    node_color=color_map,
    ax=ax
)

st.pyplot(fig)


# =========================================
# ALERT TABLE
# =========================================

st.subheader("Live Node Alerts")
st.dataframe(alerts, use_container_width=True)


# =========================================
# NETWORK METRICS
# =========================================

st.subheader("Network Metrics")

high_risk = len(alerts[alerts["Risk"] == "HIGH"])
medium_risk = len(alerts[alerts["Risk"] == "MEDIUM"])
total_nodes = len(alerts)

col1, col2, col3 = st.columns(3)

col1.metric("Total Nodes", total_nodes)
col2.metric("High Risk Nodes", high_risk)
col3.metric("Medium Risk Nodes", medium_risk)