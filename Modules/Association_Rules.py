import pandas as pd
import numpy as np

from mlxtend.frequent_patterns import apriori, association_rules
from tabulate import tabulate

df = pd.read_excel("Sheet2.xlsx")
df.columns = ["Students", "Current", "Williness", "Reason"]

print(df)

total_students = len(df)

pair_count = (
    df.groupby(["Current", "Williness"])
      .size()
      .reset_index(name="Count")
)

print(pair_count)

pair_count["Support"] = pair_count["Count"] / total_students

current_totals = df["Current"].value_counts()
pair_count["Confidence"] = (
    pair_count["Count"]
    / pair_count["Current"].map(current_totals)
)

print(pair_count)

support_matrix = pair_count.pivot(
    index="Current",
    columns="Williness",
    values="Support"
)

support_matrix = support_matrix.fillna("-")

print(support_matrix)

confidence_matrix = pair_count.pivot(
    index="Current",
    columns="Williness",
    values="Confidence"
)

confidence_matrix = confidence_matrix.fillna("-")

print(confidence_matrix)

print("-------------------------------------------------------")

print("\nSupport Table")
print(tabulate(support_matrix, headers="keys", tablefmt="github"))

print("\nConfidence Table")
print(tabulate(confidence_matrix, headers="keys", tablefmt="simple"))

print("-------------------------------------------------------------")