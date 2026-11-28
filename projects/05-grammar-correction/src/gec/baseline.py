import re
from importlib.resources import files

from symspellpy import SymSpell, Verbosity


class Rules:
    def __init__(self):
        self.spell = SymSpell(max_dictionary_edit_distance=1, prefix_length=7)
        dictionary = files("symspellpy") / "frequency_dictionary_en_82_765.txt"
        self.spell.load_dictionary(str(dictionary), term_index=0, count_index=1)
        self.cache = {}

    def word(self, word):
        if word not in self.cache:
            suggestions = self.spell.lookup(word, Verbosity.TOP, max_edit_distance=1)
            fix = word
            if suggestions:
                best = suggestions[0]
                if best.distance and best.count >= 100_000:
                    fix = best.term
            self.cache[word] = fix
        return self.cache[word]

    def __call__(self, text):
        text = re.sub(r"\b[a-z]{4,}\b(?!['’\w])", lambda m: self.word(m[0]), text)
        text = re.sub(r"\bi\b", "I", text)
        text = re.sub(r"^(\W*)([a-z])", lambda m: m[1] + m[2].upper(), text)
        text = re.sub(r"\b([Aa]) (?=[aeiou][a-z]{2,}\b)", r"\1n ", text)
        text = re.sub(r"\b([Aa])n (?=[b-df-hj-np-tv-z][a-z]{2,}\b)", r"\1 ", text)
        return text
