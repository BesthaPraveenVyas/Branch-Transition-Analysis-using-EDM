import pandas as pd
import numpy as np

df = pd.read_excel("Sheet2.xlsx")

print(df.columns)

print(df.head())

reason_count = df.groupby(["Reason"]).size().reset_index(name="Count")

print(reason_count)

import math

reason_count["probability"] = reason_count["Count"] / reason_count["Count"].sum()

print(reason_count)

reason_count["Entropy"] = reason_count["probability"].apply(
    lambda p: -p * math.log2(p) if p > 0
    else 0
)

print(reason_count)

print("==========================================")

import matplotlib.pyplot
import seaborn as sns

reason_entropy = reason_count.set_index("Reason")[["Entropy", "probability"]]

matplotlib.pyplot.figure(figsize=(20, 8))

sns.heatmap(
    reason_entropy,
    annot=True,
    cmap="Reds",
    fmt=".2f"
)

matplotlib.pyplot.title("Entropy Figures")
matplotlib.pyplot.show()

print("==============================================")

entropy_of_df = reason_count.set_index("Reason")[["Entropy"]]

probability_of_df = reason_count.set_index("Reason")[["probability"]]

matplotlib.pyplot.figure(figsize=(25, 10))

matplotlib.pyplot.subplot(1, 2, 1)

sns.heatmap(
    entropy_of_df,
    annot=True,
    cmap="Reds",
    fmt=".6f"
)

matplotlib.pyplot.title("Entropy")

matplotlib.pyplot.subplot(1, 2, 2)

sns.heatmap(
    probability_of_df,
    annot=True,
    cmap="Greens",
    fmt=".6f"
)

matplotlib.pyplot.title("Probability")

matplotlib.pyplot.show()

print("=================================================")

reason_count["Gini_Index"] = reason_count["probability"].apply(
    lambda p: p**2
)

Gini_Index = 1 - reason_count["Gini_Index"].sum()

print(reason_count)

print("The Gini Index of the Reason Count ", Gini_Index)


class TreeNode:

    def __init__(self, name):

        self.name = name
        self.child = []
        self.probability = None
        self.entropy = None


    def add_child(self, child_node):

        self.child.append(child_node)


    def display(self, level=0):

        indent = "   " * level

        if self.probability is not None and self.entropy is not None:

            print(
                f"{indent}- {self.name} | Probability: {self.probability:.6f} | Entropy: {self.entropy:.6f}"
            )

        else:

            print(f"{indent}- {self.name}")

        for child in self.child:

            child.display(level + 1)