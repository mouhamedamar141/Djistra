import streamlit as st
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from q_learning import QLearning

st.title("🚦 Application de Q-Learning - Graphe Urbain")

# Matrice de récompense personnalisable
R = np.array([
    [-1, 0, -1, -1, -1, -1],
    [0, -1, 0, -1, -1, 100],
    [-1, 0, -1, 0, -1, -1],
    [-1, -1, 0, -1, 0, -1],
    [-1, -1, -1, 0, -1, 100],
    [-1, -1, -1, -1, -1, 100]
])

ql = QLearning(R)
Q = ql.train()

start_node = st.slider("Choisissez une ville de départ (0-4)", 0, 4, 2)
path = ql.get_optimal_path(start_node)

st.write(f"🔍 Chemin optimal de {start_node} à 5 : ", ' → '.join(map(str, path)))

# Visualisation du graphe
G = nx.DiGraph()
for i in range(R.shape[0]):
    for j in np.where(R[i] >= 0)[0]:
        G.add_edge(i, j)

pos = nx.spring_layout(G, seed=42)

fig, ax = plt.subplots(figsize=(6, 5))
nx.draw(G, pos, with_labels=True, node_color='lightblue', node_size=1000, font_size=12, ax=ax)
nx.draw_networkx_edges(G, pos, ax=ax, arrowsize=20, arrowstyle='->')
st.pyplot(fig)
