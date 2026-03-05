import pandas as pd
from _0_feature_converter import all_features_list


data = pd.read_csv("balanced.csv")

# filling empty words with empty strings (otherwise they would be nan)
data["word"] = data["word"].fillna("")

words = []
for index, row in data.iterrows():
    words.append((row["word"], row["label"]))

# column names for the dataframe to use
column_names = ["word"]
for column_name, feature in all_features_list:
    column_names.append(column_name)
column_names.append("label")

# data for new dataframe (a list of lists, where each inner list represents a row)
new_data = []

for word, label in words:
    row = [word]
    for column_name, feature in all_features_list:
        row.append(feature(word))
    row.append(label)
    new_data.append(row)

new_frame = pd.DataFrame(new_data, columns=column_names)

new_frame.to_csv("features.csv", index=False)