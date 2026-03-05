import re


# using closures because otherwise, it would just try to find prefix/substring/suffix from the outer scope
def make_prefix_function(prefix):
    return lambda word: word.lower().startswith(prefix)


def make_substring_function(substring):
    return lambda word: word.lower().count(substring)


def make_suffix_function(suffix):
    return lambda word: word.lower().endswith(suffix)


def consecutive_capital_letters(word):
    for sub in re.findall(r"[A-Z]+", word):
        if len(sub) >= 2:
            return True
    return False


# converts a word into a list of feature results (True/False)
def convert_word_to_features(word):
    global all_features_list

    result_list = []
    for column_name, feature in all_features_list:
        result_list.append(feature(word))

    return result_list


# all chars in the data set (just in case this needs to be used)
# all_chars = set("abcdefghijklmnopqrstuvwxyz!\"#$%&'()*,-./0123456789:;?@^`|")
all_chars = set("abcdefghijklmnopqrstuvwxyz")

# prefixes to check for (can occur at the start of the word)
prefixes_list = all_chars.copy()
prefixes_list.update(["na", "pa", "ma", "ka", "pag", "nag", "mag", "nak", "pina", "th", "sta", "comm",
                      "c", "v", "f"])
prefixes_list = list(prefixes_list)

# substrings to check for (can occur anywhere in the word)
substrings_list = all_chars.copy()
substrings_list.update(["g", "e", "k", "c", "f", "j", "v", "z", "q", "x", "na", "ag", "ka", "pa", "ng", "ma", "ak",
                        "er", "tio", "aka", "pag", "ou", "gp", "kaka", "nag", "asa", "gt", "ah", "ll", "nak", "gk",
                        "naka", "pina", "hahah", "syo", "ih", "nap", "akak", "iw", "ya"])
substrings_list = list(substrings_list)

# suffixes to check for (can occur at the end of the word)
suffixes_list = all_chars.copy()
suffixes_list.update(["g", "e", "aha", "ess", "ch", "nt", "han", "ang", "haha", "lang", "que", "ion", "a", "o", "e",
                      "i", "r", "ng", "an", "es"])
suffixes_list = list(suffixes_list)

# other features to check for -
# this list should contain tuples of size 2 where the first element is the name of the column and the second element
# is a function that takes in a word and returns true/false depending on if the word satisfies the feature
other_features_list = [
    # word contains no characters from the Latin alphabet
    # (note: if we consider capitalization, change [a-z] to [A-Za-z])
    ("no_alphabet", lambda word: re.search(r"[a-z]", word.lower()) is None),
    # word contains a repeated consonant (e.g. "bb", "nn") other than "gg"
    ("repeated_conso", lambda word: re.search(r"([b-dfhj-np-tv-z])\1+", word.lower()) is not None),
    # word contains a letter that isn't usually used in Tagalog
    ("non_tagalog_letter", lambda word: re.search(r"cfjqvxz", word.lower()) is not None),
    # word starts with a capital letter
    ("first_letter_capitalized", lambda word: False if len(word) == 0 else "A" <= word[0] <= "Z"),
    # word contains two or more capital letters in a row
    ("consecutive_capital_letters", consecutive_capital_letters)
]

# list containing functions for all the features
# similar to other_features_list, this list contains tuples of size 2 in the format ("column_name", function)
all_features_list = []
for prefix in prefixes_list:
    all_features_list.append(("starts_with_" + prefix, make_prefix_function(prefix)))
for substring in substrings_list:
    all_features_list.append(("contains_" + substring, make_substring_function(substring)))
for suffix in suffixes_list:
    all_features_list.append(("ends_with_" + suffix, make_suffix_function(suffix)))
for feature in other_features_list:
    all_features_list.append(feature)
all_features_list.sort() # sorting makes sure it's always in the same order