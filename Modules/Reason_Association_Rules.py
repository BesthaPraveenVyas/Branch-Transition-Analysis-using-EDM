import pandas as pd
import numpy as np


from mlxtend.frequent_patterns import apriori , association_rules

df=pd.read_excel('Sheet2.xlsx')
df.columns = ["Students" , "Current" , "Willing" , "Reason"]
print(df)

total_students = len(df)


pair_count = df.groupby(["Current" , "Willing"]).size().reset_index(name = "Count")
print(pair_count)


pair_count["Support"] = pair_count["Count"] / total_students

current_totals = df["Current"].value_counts()
pair_count["Confidence"] = pair_count["Count"] / pair_count["Current"].map(current_totals)

print(pair_count)


print("==========================")

#calculating the suport and sconfidence for the branch using for the reason

#triplet counts

triplet_count = df.groupby(["Current" , "Willing" , "Reason"]).size().reset_index(name="Reason Count")

#pairs counts

pair_count = df.groupby(["Current" , "Willing"]).size().reset_index(name = "Pair Count")

triplet_count = triplet_count.merge(
	pair_count , 
	on=["Current" , "Willing"],
	how = "left",
	validate = "many_to_one"
)

print(triplet_count)

#calculate the support and confidence for those

triplet_count["Support"] = triplet_count["Reason Count"] / total_students

triplet_count["Confidence"] = triplet_count["Reason Count"] / triplet_count["Pair Count"]

print("======================================================")

#printinh in table

#pivot vade tapudu rows and columns anevi unique ga vundali they should have links, mana case lo oka pair (cse , aids) ki chala reasons tho link ayindi so manam ikada pivot vadalemu, duplication jerugutundi ani, but------->>can use [ivot_table to allow duplicates

support_triplet_matrix = triplet_count.pivot(
	index = ["Current" ,  "Willing"] , columns = "Reason" , values = "Support"
)

support_triplet_matrix = support_triplet_matrix.fillna('-')

print(support_triplet_matrix)

confidence_triplet_matrix = triplet_count.pivot(
	index = ["Current" , "Willing"] , columns = "Reason" , values = "Confidence"
)

confidence_triplet_matrix = confidence_triplet_matrix.fillna('-')

print(confidence_triplet_matrix)


print("-------------------------------------------------------")


from tabulate import tabulate

print("\n Support Table")
print(tabulate(support_triplet_matrix , headers = "keys" , tablefmt = "github"))

print("\n Confidence Table")
print(tabulate(confidence_triplet_matrix , headers = "keys" , tablefmt = "simple"))

print('----------------------------------------------')

#manam tisukunna resons anni chala pedaga vunayi so nenu em chesanu ante elanti vatini anitininkalispi oka r1, r2, r3 la rasta and vatiki nenu support and confidence value rastanu

reason_duplicates = triplet_count["Reason"].unique()

for reason in reason_duplicates: print(reason)

reason_mapping = {each_reason : f"R{i+1}" for i, each_reason in enumerate(reason_duplicates) }

triplet_count["Reason_ID"] = triplet_count["Reason"].map(reason_mapping)

support_triplet_matrix = triplet_count.pivot(
	index = ["Current" ,  "Willing"] , columns = "Reason_ID" , values = "Support"
)

support_triplet_matrix = support_triplet_matrix.fillna('-')

print(support_triplet_matrix)

confidence_triplet_matrix = triplet_count.pivot(
	index = ["Current" , "Willing"] , columns = "Reason_ID" , values = "Confidence"
)

#confidence_triplet_matrix = confidence_triplet_matrix.fillna('-')

#paina danilo manamu fillna('-') petamu kabati manaku kinda heat map lo convert avatle bcoz heat map only for the floatinf or numbers not for the strings, manaku error rakukdadu ante convert the fillna('-') to fullna(0.0)

confidence_triplet_matrix = confidence_triplet_matrix.fillna(0.0)


print(confidence_triplet_matrix)


print("-------------------------------------------------------")


from tabulate import tabulate

import matplotlib.pyplot as plt
import seaborn as sns

confidence_triplet_matrix = confidence_triplet_matrix.fillna(0.0)


plt.figure(figsize = (30 , 8))
sns.heatmap(
	confidence_triplet_matrix , annot = True , cmap = "Purples" , fmt = ".2f" 
)
plt.title("Support HeatMap")
plt.show()


