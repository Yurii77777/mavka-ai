# belief.py - how much a bond is believed. The mathematics of the graph, and nothing else: no files, no store.
#
# A thing and a concept ("Бах", "дата народження") have candidate values. Witnesses speak for a value or against it.
# This module turns their testimonies into the probability of every value.
#
# 1. How reliable a witness is: rate(right, total).
#    A witness was checked `total` times and was right `right` times. Its reliability is the mean of the Beta posterior
#    with the uniform prior (Laplace's rule of succession): (right + 1) / (total + 2).
#    Ten right of ten is 0.917, a thousand of a thousand is 0.999: little checking gives little trust.
#
#    A witness that is used in a new setting keeps its old reliability as the prior, and the new checks move it as far as
#    the data say they should: shrink() finds what the prior is worth (empirical Bayes).
#
# 2. How much one testimony weighs: weight(p) = ln(p / (1 - p)), the weight of evidence (I. J. Good), in nats.
#    A witness right in 90% weighs 2.2, in 99% weighs 4.6, in 50% weighs nothing.
#
# 3. How testimonies add up: pool().
#    Witnesses of different origins (a card, the text of the article, another source) are taken as independent given the
#    truth, so their weights add (naive Bayes). A testimony against subtracts its weight.
#    Witnesses of ONE origin are not independent: four patterns that took one word from one sentence are one witness.
#    Of the testimonies of one origin for one value only the strongest counts. This is the one assumption about
#    dependence, and it errs to the careful side: the truth lies between "the strongest" and "the sum".
#
# 4. What is believed: posterior().
#    The hypotheses are: one of the candidate values is true, or none of them is (the null, of score 0).
#    P(value) = exp(score) / (1 + sum of exp(score) over the candidates).
#    One witness of 90%: 0.90. Two of 90% for one value: 81 / 82 = 0.988.
#    One of 97% for A and one of 90% for B: A = 0.76, B = 0.21 - the stronger wins and the belief falls by itself.
#    A concept that may hold several values at once (exclusive=False) is judged value by value: P = 1 / (1 + exp(-score)).
#
# 5. A certain witness (reliability 1: the teacher) is not evidence but an observation: what it says holds, what it
#    denies does not, whatever the others say. Two certain witnesses that contradict each other share the belief.
#
# usage: python3 kb/belief.py     checks the mathematics on the examples above
import math, collections
CERTAIN = 1.0
def rate(right, total, prior=(1.0, 1.0)):            # the reliability of a witness right in `right` checks of `total`
    return (right + prior[0]) / (total + prior[0] + prior[1])
def shrink(checks):                                  # checks: (right, total, expected rate) -> how many checks the expectation is worth
    # A witness is checked in a new setting a few times, and it is known how reliable it was before. How far do the few new
    # checks move the old belief? The belief is rate(right, total, prior=(m * expected, m * (1 - expected))), and m is not
    # chosen: it is the value under which all the witnesses' new checks are most likely together (empirical Bayes, the
    # beta-binomial likelihood). If the new setting changes nothing, m comes out large and the old beliefs stay.
    lg = math.lgamma
    def like(m):
        t = 0.0
        for k, n, e in checks:
            a = m * e; b = m * (1.0 - e); t += lg(a + k) + lg(b + n - k) - lg(a + b + n) - lg(a) - lg(b) + lg(a + b)
        return t
    return max((10 ** (i / 10.0) for i in range(-10, 41)), key=like)      # from a tenth of a check to ten thousand checks
def weight(p):                                       # the weight of evidence of a witness of reliability p, in nats
    if not 0.0 < p < 1.0: raise ValueError(f"a reliability must lie strictly between 0 and 1, got {p}")
    return math.log(p / (1.0 - p))
def pool(said):                                      # said: (value, origin, reliability, sign) -> ({value: score}, values held for certain, values denied for certain)
    best = collections.defaultdict(float); sure = set(); denied = set(); seen = set()
    for value, origin, p, sign in said:
        seen.add(value)
        if p >= CERTAIN: (sure if sign > 0 else denied).add(value); continue
        k = (value, origin, sign > 0); w = weight(p)
        if k not in best or w > best[k]: best[k] = w
    score = dict.fromkeys(seen, 0.0)
    for (value, origin, pro), w in best.items(): score[value] += w if pro else -w
    return score, sure - denied, denied
def posterior(score, exclusive=True):                # {value: score} -> {value: probability}
    if not exclusive: return {v: 1.0 / (1.0 + math.exp(-s)) for v, s in score.items()}
    m = max(max(score.values(), default=0.0), 0.0); z = math.exp(-m) + sum(math.exp(s - m) for s in score.values())
    return {v: math.exp(s - m) / z for v, s in score.items()}
def judge(said, exclusive=True):                     # all of it: testimonies -> {value: probability}
    score, sure, denied = pool(said)
    if exclusive and sure: return {v: (1.0 / len(sure) if v in sure else 0.0) for v in score}
    out = posterior({v: s for v, s in score.items() if v not in denied and v not in sure}, exclusive)
    out.update(dict.fromkeys(sure, 1.0)); out.update(dict.fromkeys(denied, 0.0)); return out
def check():
    near = lambda a, b: abs(a - b) < 5e-4
    assert near(rate(10, 10), 0.9167) and near(rate(1000, 1000), 0.9990) and near(rate(0, 0), 0.5)
    assert near(weight(0.5), 0.0) and near(weight(0.9), 2.1972)
    assert shrink([(9, 10, 0.9)] * 50) > 1000 and shrink([(0, 10, 0.9), (10, 10, 0.9)] * 25) < 1                 # the new checks agree with the old belief; or they do not
    assert near(judge([("a", "card", 0.9, 1)])["a"], 0.9)                                          # one witness: its own reliability
    assert near(judge([("a", "card", 0.9, 1), ("a", "text", 0.9, 1)])["a"], 81 / 82)               # two origins agree
    assert near(judge([("a", "text", 0.9, 1), ("a", "text", 0.9, 1)])["a"], 0.9)                   # one origin twice is one witness
    assert near(judge([("a", "text", 0.9, 1), ("a", "text", 0.97, 1)])["a"], 0.97)                 # ... and the strongest of them counts
    j = judge([("a", "card", 0.97, 1), ("b", "text", 0.9, 1)]); assert near(j["a"], 0.7638) and near(j["b"], 0.2126)     # a conflict
    assert near(judge([("a", "card", 0.9, 1), ("a", "text", 0.9, -1)])["a"], 0.5)                  # for and against of one strength
    j = judge([("a", "card", 0.99, 1), ("a", "text", 0.99, 1), ("a", "teacher", CERTAIN, -1), ("b", "text", 0.9, 1)])
    assert j["a"] == 0.0 and near(j["b"], 0.9)                                                     # a certain denial tears the bond, the rest is judged without it
    j = judge([("a", "card", 0.99, 1), ("b", "teacher", CERTAIN, 1)]); assert j == {"a": 0.0, "b": 1.0}                  # a certain word holds
    j = judge([("a", "card", 0.9, 1), ("b", "text", 0.9, 1)], exclusive=False); assert near(j["a"], 0.9) and near(j["b"], 0.9)   # several values may hold at once
    assert near(sum(judge([(v, "o%d" % i, 0.6 + 0.03 * i, 1) for i, v in enumerate("abcdefgh")]).values()) + 1 / (1 + sum(math.exp(weight(0.6 + 0.03 * i)) for i in range(8))), 1.0)
    print("belief: the mathematics holds")
if __name__ == "__main__": check()
