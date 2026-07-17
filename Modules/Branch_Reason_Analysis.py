import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules
import numpy as np
import matplotlib.pyplot as plt

df = pd.read_excel('Sheet2.xlsx')

df.columns = ["Students", "Current", "Willing", "Reason"]

print(df)

total_students = len(df)

pair_count = df.groupby(["Current" , "Willing"]).size().reset_index(name = "Count")

print(pair_count)

pair_count["Support"] = pair_count["Count"] / total_students

pair_count["Confidence"] = pair_count["Count"] / pair_count["Current"].map(pair_count["Current"].value_counts)

print(pair_count)


print('===================================================')


triple_count = df.groupby(["Current" , "Willing" , "Reason"]).size().reset_index(name = "Reason Count")

triple_count = triple_count.merge(pair_count , on = ["Current" , "Willing"] , how = "left" , validate = "many_to_one")


triple_count["Support"] = triple_count["Reason Count"] / total_students

triple_count["Confidence"] = triple_count["Reason Count"] / triple_count["Count"]


support_triple_matrix = triple_count.pivot(
    index=["Current", "Willing"],
    columns="Reason",
    values="Support"
).fillna('-')


confidence_triple_matrix = triple_count.pivot(
    index=["Current", "Willing"],
    columns="Reason",
    values="Confidence"
).fillna(0.0)