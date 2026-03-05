import pandas as pd
import random


make_balanced = False  # set to False if you don't want to balance (just get the raw data)
undersample = False  # set to True if you want to reduce samples from the most sampled classes

data = pd.read_csv("inputs/train_set.csv")

# filling empty words with empty strings (otherwise they would be nan)
data["word"] = data["word"].fillna("")

if not make_balanced:
    words = []
    for index, row in data.iterrows():
        words.append((row["word"], row["label"]))
    new_frame = pd.DataFrame(words, columns=["word", "label"])
    new_frame.to_csv("balanced.csv", index=False)
    exit()

fil_words = set()
eng_words = set()
oth_words = set()
for index, row in data.iterrows():
    word = row["word"]
    label = row["label"]

    if label == "FIL":
        fil_words.add(word)
    elif label == "ENG":
        eng_words.add(word)
    elif label == "OTH":
        oth_words.add(word)

if undersample:
    num_needed = len(oth_words)
    new_fil_words = random.choices(list(fil_words), k=num_needed)
    new_eng_words = random.choices(list(eng_words), k=num_needed)
    new_oth_words = oth_words
else:
    new_fil_words = list(fil_words)
    new_eng_words = []
    new_oth_words = []

    # duplicating ENG and OTH words to balance out the dataset
    while len(new_eng_words) < len(new_fil_words):
        if len(new_eng_words) + len(eng_words) <= len(new_fil_words):
            new_eng_words.extend(eng_words)
        else:
            num_needed = len(new_fil_words) - len(new_eng_words)
            words_to_add = random.choices(list(eng_words), k=num_needed)
            new_eng_words.extend(words_to_add)

    while len(new_oth_words) < len(new_fil_words):
        if len(new_oth_words) + len(oth_words) <= len(new_fil_words):
            new_oth_words.extend(oth_words)
        else:
            num_needed = len(new_fil_words) - len(new_oth_words)
            words_to_add = random.choices(list(oth_words), k=num_needed)
            new_oth_words.extend(words_to_add)

print("Num of fil words:", len(new_fil_words))
print("Num of eng words:", len(new_eng_words))
print("Num of oth words:", len(new_oth_words))

words = []
for word in new_fil_words:
    words.append((word, "FIL"))
for word in new_eng_words:
    words.append((word, "ENG"))
for word in new_oth_words:
    words.append((word, "OTH"))

# sorting the words to make the output consistent (not really necessary but doing this just in case)
words.sort()

new_frame = pd.DataFrame(words, columns=["word", "label"])
new_frame.to_csv("balanced.csv", index=False)