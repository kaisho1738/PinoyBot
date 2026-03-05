# Trains the model, and lets you evaluate it using the validation set.

import pickle

import pandas as pd
import numpy as np
import re
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import ComplementNB, BernoulliNB, CategoricalNB
from sklearn.tree import DecisionTreeClassifier, plot_tree

from _0_feature_converter import convert_word_to_features


data = pd.read_csv("features.csv")

# filling empty words with empty strings (otherwise they would be nan)
data["word"] = data["word"].fillna("")

data.drop("word", axis=1, inplace=True) # removing word column since it's not a feature

y = data["label"].to_numpy() # y is the target values
data.drop("label", axis=1, inplace=True) # removing label column so the remaining array contains only features

features = data.columns.tolist() # getting feature names
X = data.to_numpy() # converting the dataframe into a numpy array

model = RandomForestClassifier()
model.fit(X, y) # training the bot using the train set

#plt.figure(figsize=(12,8))
#plot_tree(model, feature_names=features)
#plt.savefig("outputs/decision_tree.pdf")

# now, testing the bot using the validation set
validation_set = pd.read_csv("inputs/validation_set.csv")

# filling empty words with empty strings (otherwise they would be nan)
validation_set["word"] = validation_set["word"].fillna("")

words_validation = []
y_validation = []
for index, row in validation_set.iterrows():
    words_validation.append(row["word"])
    y_validation.append(row["label"])
X_validation = [convert_word_to_features(word) for word in words_validation]

prediction_list = model.predict(X_validation)

num_correct = 0
num_incorrect = 0
correct_dict = {}
incorrect_dict = {}
for word, prediction, answer in zip(words_validation, prediction_list, y_validation):
    key = (word, prediction, answer)
    #result = f"{word:<20}     Prediction: {prediction},     Answer: {answer}"
    if prediction == answer:
        correct_dict[key] = correct_dict.get(key, 0) + 1
        num_correct += 1
    else:
        incorrect_dict[key] = incorrect_dict.get(key, 0) + 1
        num_incorrect += 1

correct_list = []
incorrect_list = []
for key, count in correct_dict.items():
    word, prediction, answer = key
    correct_list.append((word, prediction, answer, count))
for key, count in incorrect_dict.items():
    word, prediction, answer = key
    incorrect_list.append((word, prediction, answer, count))

correct_list.sort(key=lambda x: (x[2], -x[3], x[1], x[0]))
incorrect_list.sort(key=lambda x: (x[2], -x[3], x[1], x[0]))

correct_strlist = []
incorrect_strlist = []
for word, prediction, answer, count in correct_list:
    correct_strlist.append(f"{word:<20}     Prediction: {prediction},     Answer: {answer},     Count: {count}")
for word, prediction, answer, count in incorrect_list:
    incorrect_strlist.append(f"{word:<20}     Prediction: {prediction},     Answer: {answer},     Count: {count}")

num_correct_unique = len(correct_list)
num_incorrect_unique = len(incorrect_list)

accuracy = "{:.2f}%".format(num_correct / (num_correct + num_incorrect) * 100)
accuracy_unique = "{:.2f}%".format(num_correct_unique / (num_correct_unique + num_incorrect_unique) * 100)

print("Correct: ", num_correct, " (", num_correct_unique, " unique)", sep="")
print("Incorrect: ", num_incorrect, " (", num_incorrect_unique, " unique)", sep="")
print("Accuracy: ", accuracy, " (", accuracy_unique, " unique)", sep="")

print("\nConfusion matrix:")
print(confusion_matrix(y_validation, prediction_list))

print("\nClassification report:")
print(classification_report(y_validation, prediction_list))

with open("outputs/correct_words.txt", "w") as file:
    file.write("\n".join(correct_strlist))
with open("outputs/incorrect_words.txt", "w") as file:
    file.write("\n".join(incorrect_strlist))

print("Correct and incorrect words saved to files.")

with open('trained_model.pkl', 'wb') as f:
    pickle.dump(model, f)