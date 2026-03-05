# Tests the model using the test set.

import pickle
import pandas as pd
from sklearn.metrics import confusion_matrix, classification_report

from _0_feature_converter import convert_word_to_features


# loads the previously trained model
with open('trained_model.pkl', 'rb') as f:
    model = pickle.load(f)

test_set = pd.read_csv("inputs/test_set.csv")

# filling empty words with empty strings (otherwise they would be nan)
test_set["word"] = test_set["word"].fillna("")

words_test = []
y_test = []
for index, row in test_set.iterrows():
    words_test.append(row["word"])
    y_test.append(row["label"])
X_test = [convert_word_to_features(word) for word in words_test]

prediction_list = model.predict(X_test)

print("\nTEST SET RESULTS\n")

num_correct = 0
num_incorrect = 0
correct_dict = {}
incorrect_dict = {}
for word, prediction, answer in zip(words_test, prediction_list, y_test):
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
print(confusion_matrix(y_test, prediction_list))

print("\nClassification report:")
print(classification_report(y_test, prediction_list))

with open("outputs/correct_words.txt", "w") as file:
    file.write("\n".join(correct_strlist))
with open("outputs/incorrect_words.txt", "w") as file:
    file.write("\n".join(incorrect_strlist))

print("Correct and incorrect words saved to files.")