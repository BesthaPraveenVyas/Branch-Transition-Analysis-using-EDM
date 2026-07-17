import pandas as pd
import numpy as np

from mlxtend.frequent_patterns import apriori, association_rules

df=pd.read_excel('Sheet2.xlsx')
df.columns = ["Students" , "Current" , "Williness" , "Reason"]
print(df)

total_students = len(df)


pair_count = df.groupby(["Current" , "Williness"]).size().reset_index(name = "Count")
print(pair_count)


pair_count["Support"] = pair_count["Count"] / total_students

current_totals = df["Current"].value_counts()
pair_count["Confidence"] = pair_count["Count"] / pair_count["Current"].map(current_totals)

print(pair_count)

support_matrix = pair_count.pivot(
	index = "Current" , columns = "Williness" , values = "Support"
)

support_matrix = support_matrix.fillna(0.0)

print(support_matrix)

confidence_matrix = pair_count.pivot(
	index = "Current" , columns = "Williness" , values = "Confidence"
)

confidence_matrix = confidence_matrix.fillna(0.0)

print(confidence_matrix)


print("-------------------------------------------------------")


from tabulate import tabulate

print("\n Support Table")
print(tabulate(support_matrix , headers = "keys" , tablefmt = "github"))

print("\n Confidence Table")
print(tabulate(confidence_matrix , headers = "keys" , tablefmt = "simple"))


print('-------------------------------------------------------------')

import matplotlib.pyplot as plt
import seaborn as sns

support_matrix = support_matrix.round(2)
confidence_matrix = confidence_matrix.round(2)

plt.figure(figsize = (10,5))
sns.heatmap(
	support_matrix, annot = True , cmap = "Blues" , fmt = ".2f" 
)
plt.title("Support HeatMap")
plt.show()


#if manaku rgb colours kavali ante manam okati import chesukovali that is

from matplotlib.colors import LinearSegmentedColormap

colour_code = (44/255 , 202/255 , 75/255)

custom_cmap = LinearSegmentedColormap.from_list("White to Green" , ["White" , colour_code])

plt.figure(figsize = (10 , 5))
sns.heatmap(
	support_matrix , annot = True , cmap = custom_cmap , fmt = ".5f"
)

plt.title("Support table")
plt.show()



print("-------------------------------------------------")

import matplotlib.pyplot as plt
import seaborn as sns

#creating the copy of the pair_count dataframe
bar_data = pair_count.copy()

plt.figure(figsize = (10,5))
sns.barplot(
	data = bar_data , x = "Current" , y = "Support" , hue = "Williness"
)

plt.title("Support using the Bar PLot")

plt.ylabel("Support")
plt.xlabel("Current Branch")
plt.legend(title = "Williness Branch")

plt.show()


print("---------------------------------------------------------")

import networkx as nx

import matplotlib.pyplot as plt

edges = pair_count[["Current" , "Williness" , "Support"]] #each row becomes a graph

#graph creation

graph = nx.DiGraph()

for index , row in edges.iterrows():
	graph.add_edge(row["Current"] , row["Williness"] , weight = row["Support"])


plt.figure(figsize = (10,5))

pos = nx.spring_layout(graph)

nx.draw_networkx_nodes(graph , pos , node_size=2000 , node_color = "lightgreen")

weights = [graph[u][v]['weight']*10 for u,v in graph.edges()]  # scale for visibility
nx.draw_networkx_edges(graph, pos, width=weights, arrowstyle='-|>', arrowsize=20)

# Draw labels
nx.draw_networkx_labels(graph, pos, font_size=12, font_weight='bold')

plt.title("Branch Preference Network Graph")
plt.axis('off')
plt.show()

print('===============================================')
