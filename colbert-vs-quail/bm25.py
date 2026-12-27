"""BM25: rank rows by how often they contain the query's exact words. Common words count less, and so do long rows."""
import math, re, numpy as np
from collections import Counter
words = lambda text: re.findall(r"[a-z0-9]+", text.lower())
class BM25:
    def __init__(self, texts):
        self.counts = [Counter(words(t)) for t in texts]; self.length = np.array([sum(c.values()) for c in self.counts]); self.rows_with = Counter(w for c in self.counts for w in c)
    def scores(self, query):
        n = len(self.counts); s = np.zeros(n)
        for w in words(query):
            tf = np.array([c[w] for c in self.counts]); rarity = math.log(1 + (n - self.rows_with[w] + .5) / (self.rows_with[w] + .5))
            s += rarity * tf * 2.2 / (tf + 1.2 * (.25 + .75 * self.length / self.length.mean()))
        return s
