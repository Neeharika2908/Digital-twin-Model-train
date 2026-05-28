import networkx as nx
import matplotlib.pyplot as plt


# =========================================
# CREATE NETWORK TOPOLOGY
# =========================================

def create_network():

    G = nx.Graph()

    # Add nodes
    nodes = [
        "Firewall",
        "Server",
        "Router",
        "Switch",
        "PC1",
        "PC2",
        "PC3",
        "IoT1",
        "IoT2",
        "Database"
    ]

    G.add_nodes_from(nodes)

    # Add edges
    edges = [
        ("Firewall", "Router"),
        ("Router", "Switch"),
        ("Switch", "Server"),
        ("Switch", "PC1"),
        ("Switch", "PC2"),
        ("Switch", "PC3"),
        ("Switch", "IoT1"),
        ("Switch", "IoT2"),
        ("Server", "Database")
    ]

    G.add_edges_from(edges)

    return G


# =========================================
# DRAW NETWORK
# =========================================

def draw_network(G):

    plt.figure(figsize=(10, 7))

    pos = nx.spring_layout(G, seed=42)

    nx.draw(
        G,
        pos,
        with_labels=True,
        node_size=3000,
        font_size=10
    )

    plt.title("Cybersecurity Digital Twin")

    plt.show()


# =========================================
# MAIN
# =========================================

if __name__ == "__main__":

    G = create_network()

    draw_network(G)