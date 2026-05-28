isolated_nodes = []


# =========================================
# ISOLATE NODE
# =========================================

def isolate_node(node):

    if node not in isolated_nodes:

        isolated_nodes.append(node)

        print(f"\nALERT: {node} ISOLATED")


# =========================================
# SHOW ISOLATED NODES
# =========================================

def show_isolated_nodes():

    print("\nIsolated Nodes:")

    for node in isolated_nodes:
        print(node)