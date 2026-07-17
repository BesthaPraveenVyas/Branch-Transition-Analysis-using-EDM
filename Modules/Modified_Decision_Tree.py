import pandas as pd
import numpy as np

df = pd.read_excel("Sheet2.xlsx")

df.columns = ["Students" , "Current" , "Willing" , "Reason"]

print(df.columns)

print(df.head())

reason_count = df.groupby(["Reason"]).size().reset_index(name = "Reason Count")

print(reason_count) #indulo manamu oka oka reason yoka count kanipetamu now we will calculate the entropy and information gain from this in the using formulas

import math

#adding a column in the df of rasons_count by

reason_count["probability"] = reason_count["Reason Count"] / reason_count["Reason Count"].sum()

print(reason_count)

#calculating the entropy by making the function call

reason_count["Entropy"] = reason_count["probability"].apply(
			lambda p:-p * math.log2(p) if p>0 
			else 0		
				)

print(reason_count)

print('==========================================')
#indulo mananmu just okasari heat map calculation of the entropy and the probaboility draw chesamu.

import matplotlib.pyplot 
import seaborn as sns

reason_entropy = reason_count.set_index("Reason")[["Entropy" , "probability"]]

matplotlib.pyplot.figure(figsize = (20,8))
sns.heatmap(
	reason_entropy , annot = True , cmap = "Reds" , fmt = ".2f"
	) 


matplotlib.pyplot.title("Entropy Figures")
matplotlib.pyplot.show()

print('==============================================')

entropy_of_df = reason_count.set_index("Reason")[["Entropy"]]

probability_of_df = reason_count.set_index("Reason")[["probability"]]

matplotlib.pyplot.figure(figsize = (25,10))
matplotlib.pyplot.subplot(1,2,1)
sns.heatmap(entropy_of_df , annot = True , cmap = "Reds" , fmt = ".6f")
matplotlib.pyplot.title("Entropy")

matplotlib.pyplot.subplot(1,2,2)
sns.heatmap(probability_of_df , annot = True , cmap = "Greens" , fmt = ".6f")
matplotlib.pyplot.title("Probaility")

matplotlib.pyplot.show()


print('===================================================')

total_students = len(df)

reason_count = df.groupby(["Current" , "Willing"]).size().reset_index(name = "[C->W] Count")
print(reason_count)


reason_count["Support"] = reason_count["[C->W] Count"] / total_students

current_totals = df["Current"].value_counts()
reason_count["Confidence"] = reason_count["[C->W] Count"] / reason_count["Current"].map(current_totals)

print(reason_count)


print('=====================================================')

#making the decision tree from two different df we actually have

from anytree import Node , RenderTree , PreOrderIter

SoC = Node("SoC")



from anytree import Node, PreOrderIter
import networkx as nx
import matplotlib.pyplot as plt
import pandas as pd
import math

# Load data
df = pd.read_excel("Sheet2.xlsx")
df.columns = ["Students", "Current", "Willing", "Reason"]

# Compute counts, support, confidence
total_students = len(df)
cw_count = df.groupby(["Current", "Willing"]).size().reset_index(name="[C->W] Count")
current_totals = df["Current"].value_counts()
cw_count["Support"] = cw_count["[C->W] Count"] / total_students
cw_count["Confidence"] = cw_count["[C->W] Count"] / cw_count["Current"].map(current_totals)

# Reason metrics
reason_metrics = df.groupby(["Current","Willing","Reason"]).size().reset_index(name="Count")
reason_metrics["Probability"] = reason_metrics["Count"] / reason_metrics["Count"].sum()
reason_metrics["Entropy"] = reason_metrics["Probability"].apply(lambda p: -p*math.log2(p) if p>0 else 0)

# Build AnyTree
SoC = Node("SoC")

for _, row in cw_count.iterrows():
    # Level 1: Current node
    current_node = None
    for child in SoC.children:
        if child.name == row["Current"]:
            current_node = child
            break
    if not current_node:
        current_node = Node(row["Current"], parent=SoC)

    # Level 2: Willing node
    willing_node = Node(f'{row["Willing"]} (Total={row["[C->W] Count"]})', parent=current_node)

    # Level 3: Reason nodes with metrics
    reasons = reason_metrics[(reason_metrics["Current"]==row["Current"]) & (reason_metrics["Willing"]==row["Willing"])]
    for _, r in reasons.iterrows():
        reason_node = Node(f'{r["Reason"]} (Count={r["Count"]})', parent=willing_node)
        Node(f'Prob={r["Probability"]:.2f}', parent=reason_node)
        Node(f'Entropy={r["Entropy"]:.2f}', parent=reason_node)
        Node(f'Support={r["Count"]/total_students:.2f}', parent=reason_node)
        Node(f'Confidence={r["Count"]/row["[C->W] Count"]:.2f}', parent=reason_node)

# Convert AnyTree to NetworkX
G = nx.DiGraph()
for node in PreOrderIter(SoC):
    G.add_node(node.name)
    if node.parent:
        G.add_edge(node.parent.name, node.name)

# Hierarchy layout
def hierarchy_pos(G, root, width=1., vert_gap=0.2, xcenter=0.5, pos=None):
    if pos is None:
        pos = {root: (xcenter, 1.0)}
    children = list(G.successors(root))
    if children:
        dx = width / len(children)
        nextx = xcenter - width/2 - dx/2
        for child in children:
            nextx += dx
            pos[child] = (nextx, pos[root][1] - vert_gap)
            pos = hierarchy_pos(G, child, width=dx, vert_gap=vert_gap, xcenter=nextx, pos=pos)
    return pos

pos = hierarchy_pos(G, root=SoC.name)

# Draw tree
plt.figure(figsize=(250,150))
nx.draw_networkx_nodes(G, pos, node_size=2500, node_color="lightgreen")
nx.draw_networkx_edges(G, pos, arrowstyle='-|>', arrowsize=15)
nx.draw_networkx_labels(G, pos, font_size=10, font_weight='bold')
plt.axis('off')
plt.title("Decision Tree with Metrics")
plt.show()

