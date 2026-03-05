# this file splits the raw dataset 70/15/15 for train, validation, and test, respectively

# IMPORTANT:
# Unless there are any issues, please do not overwrite the csv files currently in the inputs folder,
# because I think it would be good for everyone to have the same input files to keep everything consistent.
# This file is here just to show how the split was done.

import pandas as pd
from sklearn.model_selection import train_test_split

data = pd.read_csv("../inputs/final_annotations.csv")

# filling empty words with empty strings (otherwise they would be nan)
data.fillna("", inplace=True)

# 70-15-15 split
train_set, remaining_set = train_test_split(data, train_size=0.7)
validation_set, test_set = train_test_split(remaining_set, train_size=0.5)

# sorting the values by word_id (mostly just for visualization, so we can see that it's actually split 70/15/15)
train_set.sort_values(by="word_id", inplace=True)
validation_set.sort_values(by="word_id", inplace=True)
test_set.sort_values(by="word_id", inplace=True)

# outputting the .csv files - these needs to be moved to the "inputs" folder manually (at your own discretion)
train_set.to_csv("train_set.csv", index=False)
validation_set.to_csv("validation_set.csv", index=False)
test_set.to_csv("test_set.csv", index=False)