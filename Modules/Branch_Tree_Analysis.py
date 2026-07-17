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

#top node is SoC

SoC = Node("SoC")

#manamu prati row lo motham data kavali so manamu index ni declare cheyamu anduke (_) pedtamu for taruvatha dani menaing vacheso "dont care"


#looping for each current -> willing pair
for _, row_data in reason_count.iterrows():	
	current_node = None
	for child in SoC.children:
		if child.name == row_data["Current"]:
			current_node = child
			break;
#runes once after checking all chldren, only creates new node if no existing nodes was found matching to the children and current branch

	if not current_node:
		current_node = Node(row_data["Current"] , parent = SoC)


#level 2 to pair the willing from the parent nodes

willing_node = Node(f'{row_data["Willing"]} (Total = {row_data["[C->W] Count"]})' , parent = current_node)
'''
#level 3 to add reasons for the individual current and willing pair, filters out the pairs and reason for tha associlation rules
reason_entropy = reason_count.copy()

reasons = reason_entropy[(reason_entropy["Current"] == row_data["Current"]) & (reason_entropy["Willing"] == row_data["Willing"])]

for _, reason_row in reasons.iterrows():
	reason_node = Node(f'{reason_row["Reason"]} : {reason_row["Count"]}' , parent = willing_node)
	Node(f'Probability = {reason_row["probability"]: .3f}' , parent = reason_node)
	Node(f'Entropy = {reason_row["Entropy"]: .3f}' , parent = reason_node)
	Node(f'Support = {reason_row["Count"] / len(df): .3f}' , parent = reason_node)
	Node(f'Confidence = {reason_row["Count"] / row_data["[C->W] Count"]: .3f}' , parent = reason_node)
    	
			
#level4 add the reasons and the metrics like support and confidence and the entorpy and the probability    

'''


print("======================================================")

#error due to the linkage of two data frames diffucult to fetch the value of the rasons string, so we decided tomake a dta frame for the reasons using both groupby

reason_entropy = df.groupby(["Current" , "Willing" , "Reason"]).size().reset_index(name = "Count")

reason_entropy["Probability"] = reason_entropy["Count"] / reason_entropy["Count"].sum()

reason_entropy["Entropy"] = reason_entropy["Probability"].apply(
			lambda p:-p * math.log2(p) if p>0 
			else 0	)

#level 3 makinf the reasons and linking with the association rules

reasons = reason_entropy[
	(reason_entropy["Current"] == row_data["Current"]) & 
	(reason_entropy["Willing"] == row_data["Willing"])
]

for _, reason_row in reasons.iterrows():
	reason_node = Node(f'{reason_row["Reason"]} : {reason_row["Count"]}' , parent = willing_node)
	Node(f'Probability = {reason_row["Probability"]: .3f}' , parent = reason_node)
	Node(f'Entropy = {reason_row["Entropy"]: .3f}' , parent = reason_node)
	Node(f'Support = {reason_row["Count"] / len(df): .3f}' , parent = reason_node)
	Node(f'Confidence = {reason_row["Count"] / row_data["[C->W] Count"]: .3f}' , parent = reason_node)	

print("=============================")


from anytree import Node, PreOrderIter
import networkx as nx
import matplotlib.pyplot as plt

# Assuming SoC tree is built as in your code

G = nx.DiGraph()

# Add all nodes and edges from the AnyTree
for node in PreOrderIter(SoC):
    G.add_node(node.name)  # Add the node itself
    if node.parent:
        G.add_edge(node.parent.name, node.name)  # Add edge to parent

# Function for hierarchical layout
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

plt.figure(figsize=(25,15))
nx.draw_networkx_nodes(G, pos, node_size=2500, node_color="lightgreen")
nx.draw_networkx_edges(G, pos, arrowstyle='-|>', arrowsize=15)
nx.draw_networkx_labels(G, pos, font_size=10, font_weight='bold')
plt.axis('off')
plt.title("Decision Tree")
plt.show()






