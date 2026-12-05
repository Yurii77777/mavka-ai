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
#    Witnesses that are independent given the truth add their weights (naive Bayes). A testimony against subtracts.
#    A witness that repeats itself is one witness: of its testimonies for one value the strongest counts.
#    Witnesses are not always independent: two readers of one sentence, a source that rewrites another. What a witness
#    copied is not its own word. Its weight counts by the share that is its own: the product of (1 - the share it copies
#    from w0) over the other witnesses w0 that stand by the same value. The shares are measured: see 6.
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
# 6. Who copies whom: dependence().
#    X. L. Dong, L. Berti-Equille, D. Srivastava, "Integrating Conflicting Data: The Role of Source Dependence", PVLDB 2009
#    (the model Accu, equations 12-17, with the truth taken as a probability as in AccuPR, 29-33).
#    Two witnesses speak of the same things. Of one thing they say the same value or different ones. If they are
#    independent, with accuracies a1 and a2 and n false values to choose from:
#        the same true value  a1 * a2;   the same false value  (1 - a1) * (1 - a2) / n;   different values  the rest.
#    If witness 1 copies a share c of its words from witness 2, a copied word is true as often as witness 2 is:
#        the same true value  a2 * c + a1 * a2 * (1 - c);   the same false value  (1 - a2) * c + ... * (1 - c);
#        different values  the rest * (1 - c).
#    A shared false value is all but impossible for independent witnesses and usual for a copier: this is the signal.
#    A shared true value says little. A different value speaks for independence.
#    Whether a shared value is true is not known for certain: it is the probability pi that the other witnesses give
#    it (0.5 when nobody else speaks), and both cases are summed. So the witnesses need no key of right answers.
#    Three hypotheses are compared by Bayes: independent; 1 copies from 2; 2 copies from 1. The share c is not chosen:
#    it is summed out over a uniform prior. What pool() takes is the expected share: P(1 copies from 2) * E(c).
#    The prior of dependence (alpha) and n are not chosen either: alpha is learned from all the pairs of a kind (pairs
#    of one origin, pairs of different origins) as the rate of the pairs found dependent, and n is the one under which
#    all the observations are most likely (empirical Bayes). A pair that was never seen together gets the prior.
#    Read the share, not P(dependent): a copier of a share next to nothing cannot be told from an independent witness,
#    and need not be - what it copies weighs next to nothing.
#
# 7. Two layers: what a source says, and whether what it says is true: judge(..., source=...).
#    X. L. Dong et al., "Knowledge-Based Trust: Estimating the Trustworthiness of Web Sources", PVLDB 2015 (the
#    multi-layer model, equations 5-6 and 22).
#    A witness is an extractor: it reads an origin (a card, the text of an article, a file of another source). Two things
#    can go wrong, and they are different things: the extractor read what the origin does not say, or the origin says
#    what is not so. Three extractors of one text that agree show well what the text says; they show nothing more about
#    whether the text is right.
#    Layer 1, the extraction: the extractors of one origin are pooled as in 3-4. What comes out is c, the probability
#    that the origin says the value (and "none": that it says none of the values read from it).
#    Layer 2, the truth. The world of a concept of a thing is the same at both layers, and it is the world of point 4:
#    the K values somebody named and one more, "none of them" - K + 1 states, all alike before anybody speaks. An
#    origin is right in a share `a` of what it says; when it is wrong, it says one of the K other states, any of them as
#    likely as another (equation 5 of the paper: a wrong source picks among the false values).
#      c(x): how surely the origin says x: layer 1, judged over the same K + 1 states. A state nobody read from this
#            origin (a value only other origins named, and "none of them") has no evidence here, the score 0 of point 4.
#            So a reading that weighs nothing (reliability 0.5) leaves all the states alike, at both layers.
#      q(x) = a * c(x) + (1 - a) * (1 - c(x)) / K: how surely x is true by this origin alone - it says x and is right,
#            or it says another state, is wrong, and of the K states left the true one is x. The q of the K + 1 states
#            sum to one: they are the whole belief of one origin, and with one origin they are the answer.
#    The weight of the origin for a value is ln q(value) / q("none of them"); the weights of the origins add, as the
#    weights of the witnesses do in 3. A value the origin did not read weighs nothing by it. An origin that copies
#    from another counts by its own share, as in 3.
#    One extractor of precision P reading an origin of accuracy a: the value is believed at a * P + (1 - a) * (1 - P).
#    An extractor that reads exactly (reliability 1) from an origin of accuracy a: at a, however many other values the
#    other witnesses name (without the division by K it would fall to a / (a + (K - 1) * (1 - a))). With a = 1 for
#    every origin the two layers are the one layer of 3-4, to the digit: that was the model before, "the sources are
#    never wrong".
#    A concept of several values (not exclusive) is judged value by value: each is a world of its own, K = 1.
#    The paper lets a source say several values and sums approximately (equations 23-25); here a source says one
#    value of a concept, and the sum is exact. The paper also lets an extractor that kept silent vote (its recall,
#    equations 12-14); that was measured here and brought nothing, see docs/kbt.md.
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
def own(witness, others, copied):                    # the share of a testimony that is the witness's own word, given who else says the same
    k = 1.0
    for w in others:
        if w != witness: k *= 1.0 - copied(witness, w)
    return k
def pool(said, copied=None):                         # said: (value, witness, reliability, sign) -> ({value: score}, values held for certain, values denied for certain)
    best = {}; sure = set(); denied = set(); seen = set()             # copied(w, w0): the share of its words that w copies from w0; None = nobody copies
    for value, witness, p, sign in said:
        seen.add(value)
        if witness is None: continue                 # a value that is only named, to be judged with the others: nobody stands by it
        if p >= CERTAIN: (sure if sign > 0 else denied).add(value); continue
        k = (value, witness, sign > 0); w = weight(p)
        if k not in best or w > best[k]: best[k] = w
    score = dict.fromkeys(seen, 0.0); pros = collections.defaultdict(list)
    for (value, witness, pro), w in best.items():
        if pro: pros[value].append(witness)
    for (value, witness, pro), w in best.items(): score[value] += (w * own(witness, pros[value], copied) if copied else w) if pro else -w
    return score, sure - denied, denied
def posterior(score, exclusive=True):                # {value: score} -> {value: probability}
    if not exclusive: return {v: 1.0 / (1.0 + math.exp(-s)) for v, s in score.items()}
    m = max(max(score.values(), default=0.0), 0.0); z = math.exp(-m) + sum(math.exp(s - m) for s in score.values())
    return {v: math.exp(s - m) / z for v, s in score.items()}
def settle(score, sure, denied, exclusive):          # scores and what is certain -> {value: probability}
    if exclusive and sure: return {v: (1.0 / len(sure) if v in sure else 0.0) for v in score}
    out = posterior({v: s for v, s in score.items() if v not in denied and v not in sure}, exclusive)
    out.update(dict.fromkeys(sure, 1.0)); out.update(dict.fromkeys(denied, 0.0)); return out
def stated(said, exclusive=True, copied=None):       # layer 1: the testimonies of the extractors of one origin -> {value: P(the origin says it)}
    return settle(*pool(said, copied), exclusive)
def trusted(c, a, k):                                # layer 2: an origin right in `a` of what it says says a state with probability c; a wrong origin says any of the k other states -> P(the state is true), by this origin alone
    return a * c + (1.0 - a) * (1.0 - c) / k
def judge(said, exclusive=True, copied=None, source=None):   # all of it: testimonies -> {value: probability}
    # source: witness -> (its origin, how often the origin is right in what it says). None: one layer, every witness speaks of the truth itself.
    if source is None: return settle(*pool(said, copied), exclusive)
    score = {}; by = {}; sure = set(); denied = set(); votes = {}
    for t in said:
        score[t[0]] = 0.0
        if t[1] is not None: by.setdefault(source(t[1]), []).append(t)
    for (org, a), T in by.items():
        if a >= 1.0:                                 # an origin that is never wrong: its extractors speak of the truth itself, and a certain one of them is an observation
            votes[org], su, de = pool(T, copied); sure |= su; denied |= de
        else:
            sc, su, de = pool(T, copied)
            if exclusive:                            # one world at both layers: the values named by anybody and "none of them". What the origin says is judged over all of them; a state nobody read from it has the score 0
                k = len(score); c = settle({**dict.fromkeys(score, 0.0), **sc}, su, de, True); none = trusted(max(0.0, 1.0 - sum(c.values())), a, k)
                votes[org] = {v: math.log(trusted(c[v], a, k) / none) for v in sc}      # a value the origin did not read weighs nothing by it: it stands as "none of them" does
            else:                                    # every value a world of its own: it is so, or it is not
                c = settle(sc, su, de, False); votes[org] = {v: math.log(trusted(x, a, 1) / trusted(1.0 - x, a, 1)) for v, x in c.items()}
    for org, w in votes.items():
        for v, x in w.items():                       # an origin that copies another origin of the same value counts by its own share
            score[v] += x * own(org, [o for o, w2 in votes.items() if w2.get(v, 0.0) > 0.0], copied) if copied and x > 0.0 else x
    return settle(score, sure - denied, denied, exclusive)
SHARES = [(i + 0.5) / 20 for i in range(20)]         # the share c a copier copies: summed out over these, a uniform prior
FALSE = [10.0 ** (i / 4.0) for i in range(1, 25)]    # how many false values there may be to choose from: two ... a million
def chance(a1, a2, n, c=0.0):                        # what two witnesses say of one thing -> P(the same true value), P(the same false value), P(different values); c: the share witness 1 copies from witness 2
    t = a1 * a2; f = (1.0 - a1) * (1.0 - a2) / n; d = 1.0 - t - f
    return a2 * c + t * (1.0 - c), (1.0 - a2) * c + f * (1.0 - c), d * (1.0 - c)
def watched(obs, n):                                 # obs: {(a1, a2, pi): times}; pi = P(the shared value is true) by the others, None = the values differ
    l0 = 0.0; l1 = [0.0] * len(SHARES); l2 = [0.0] * len(SHARES)    # -> ln P(obs | independent), [ln P(obs | 1 copies c from 2)], [ln P(obs | 2 copies c from 1)]
    for (a1, a2, pi), k in obs.items():
        t, f, d = chance(a1, a2, n)
        if pi is None: free = d; c1 = c2 = 0.0       # a likelihood is linear in c: c * (the copied word) + (1 - c) * (two free words)
        else: free = t * pi + f * (1.0 - pi); c1 = a2 * pi + (1.0 - a2) * (1.0 - pi); c2 = a1 * pi + (1.0 - a1) * (1.0 - pi)
        l0 += k * math.log(free)
        for i, c in enumerate(SHARES): l1[i] += k * math.log(c * c1 + (1.0 - c) * free); l2[i] += k * math.log(c * c2 + (1.0 - c) * free)
    return l0, l1, l2
def copying(like, alpha):                            # -> P(dependent), the expected share 1 copies from 2, the share 2 copies from 1, ln P(obs)
    l0, l1, l2 = like; m = max(l0, max(l1), max(l2)); k = alpha / 2.0 / len(SHARES)
    e0 = (1.0 - alpha) * math.exp(l0 - m); e1 = [k * math.exp(x - m) for x in l1]; e2 = [k * math.exp(x - m) for x in l2]; z = e0 + sum(e1) + sum(e2)
    return (sum(e1) + sum(e2)) / z, sum(c * e for c, e in zip(SHARES, e1)) / z, sum(c * e for c, e in zip(SHARES, e2)) / z, m + math.log(z)
def unseen(alpha): return alpha / 2.0 * sum(SHARES) / len(SHARES)       # the share a witness is taken to copy from one it was never seen with: the prior alone
def dependence(pairs):                               # pairs: {pair: (kind, obs)} -> n, {kind: alpha}, {pair: (P(dependent), share 1 from 2, share 2 from 1)}
    best = None; kinds = {k for k, _ in pairs.values()}
    for n in FALSE:
        like = {pr: watched(obs, n) for pr, (_, obs) in pairs.items()}; alpha = dict.fromkeys(kinds, 0.5)
        for _ in range(500):                         # alpha of a kind: the rate of its pairs found dependent (EM; the uniform prior of rate() keeps it off 0 and 1)
            got = collections.defaultdict(list)
            for pr, (kind, _) in pairs.items(): got[kind].append(copying(like[pr], alpha[kind])[0])
            new = {k: rate(sum(v), len(v)) for k, v in got.items()}; far = max((abs(new[k] - alpha[k]) for k in new), default=0.0); alpha = new
            if far < 1e-9: break
        out = {pr: copying(like[pr], alpha[kind]) for pr, (kind, _) in pairs.items()}
        total = sum(o[3] for o in out.values()) + sum(math.log(a * (1.0 - a)) for a in alpha.values())
        if best is None or total > best[0]: best = (total, n, alpha, {pr: o[:3] for pr, o in out.items()})
    return best[1:]
def check():
    near = lambda a, b: abs(a - b) < 5e-4
    assert near(rate(10, 10), 0.9167) and near(rate(1000, 1000), 0.9990) and near(rate(0, 0), 0.5)
    assert near(weight(0.5), 0.0) and near(weight(0.9), 2.1972)
    assert shrink([(9, 10, 0.9)] * 50) > 1000 and shrink([(0, 10, 0.9), (10, 10, 0.9)] * 25) < 1                 # the new checks agree with the old belief; or they do not
    assert near(judge([("a", "card", 0.9, 1)])["a"], 0.9)                                          # one witness: its own reliability
    assert near(judge([("a", "card", 0.9, 1), ("a", "text", 0.9, 1)])["a"], 81 / 82)               # two independent witnesses agree
    assert near(judge([("a", "text", 0.9, 1), ("a", "text", 0.9, 1)])["a"], 0.9)                   # a witness that repeats itself is one witness
    assert near(judge([("a", "text", 0.9, 1), ("a", "text", 0.97, 1)])["a"], 0.97)                 # ... and its strongest word counts
    j = judge([("a", "card", 0.97, 1), ("b", "text", 0.9, 1)]); assert near(j["a"], 0.7638) and near(j["b"], 0.2126)     # a conflict
    assert near(judge([("a", "card", 0.9, 1), ("a", "text", 0.9, -1)])["a"], 0.5)                  # for and against of one strength
    j = judge([("a", "card", 0.99, 1), ("a", "text", 0.99, 1), ("a", "teacher", CERTAIN, -1), ("b", "text", 0.9, 1)])
    assert j["a"] == 0.0 and near(j["b"], 0.9)                                                     # a certain denial tears the bond, the rest is judged without it
    j = judge([("a", "card", 0.99, 1), ("b", "teacher", CERTAIN, 1)]); assert j == {"a": 0.0, "b": 1.0}                  # a certain word holds
    j = judge([("a", "card", 0.9, 1), ("b", "text", 0.9, 1)], exclusive=False); assert near(j["a"], 0.9) and near(j["b"], 0.9)   # several values may hold at once
    assert near(sum(judge([(v, "o%d" % i, 0.6 + 0.03 * i, 1) for i, v in enumerate("abcdefgh")]).values()) + 1 / (1 + sum(math.exp(weight(0.6 + 0.03 * i)) for i in range(8))), 1.0)
    # a copier: what it copied is not its own word
    two = [("a", "x", 0.9, 1), ("a", "y", 0.9, 1)]
    assert near(judge(two, copied=lambda w, w0: 0.0)["a"], 81 / 82)                                # nobody copies: the weights add
    assert near(judge(two, copied=lambda w, w0: 1.0 if w == "y" else 0.0)["a"], 0.9)               # y copies all from x: one witness is left
    assert near(judge(two, copied=lambda w, w0: 0.5 if w == "y" else 0.0)["a"], 27 / 28)           # y copies half: it counts by half, 9 * 3 to 1
    assert near(judge(two + [("b", "z", 0.9, 1)], copied=lambda w, w0: 1.0 if w == "y" else 0.0)["b"], 9 / 19)   # a copier does not outvote the third
    assert near(judge([("a", "x", 0.9, 1), ("b", None, 0.5, 1)], copied=lambda w, w0: 1.0)["b"], 1 / 11)          # a value nobody stands by is judged too, and copies from nobody
    assert near(sum(chance(0.9, 0.8, 100)), 1.0) and near(sum(chance(0.9, 0.8, 100, 0.3)), 1.0) and near(chance(0.9, 0.8, 100, 1.0)[0], 0.8)
    # who copies whom is found from what the witnesses say, without a key of right answers
    import random
    def world(c, a1=0.8, a2=0.9, a3=0.9, things=3000, n=50, seed=1):     # witness 1 copies the share c of its words from witness 2; witness 3 is on its own
        r = random.Random(seed); says = lambda a: 0 if r.random() < a else r.randint(1, n); obs = collections.Counter()
        for _ in range(things):
            v2 = says(a2); v1 = v2 if r.random() < c else says(a1); v3 = says(a3)
            obs[(a1, a2, round(judge([(v3, "3", a3, 1), (v1, None, 0.5, 1)])[v1], 3) if v1 == v2 else None)] += 1
        return obs
    free = world(0.0); half = world(0.5); n, alpha, got = dependence({"free": ("p", free), "half": ("p", half), "free2": ("p", world(0.0, seed=2)), "half2": ("p", world(0.5, seed=3))})
    assert got["free"][1] + got["free"][2] < 0.02 and got["free2"][1] + got["free2"][2] < 0.02    # independent witnesses: nothing is taken as copied
    assert got["half"][0] > 0.99 and abs(got["half"][1] - 0.5) < 0.05 and got["half"][2] < 0.1     # the copier is found, with its share and its direction
    assert abs(got["half2"][1] - 0.5) < 0.05 and n in FALSE and 0.3 < alpha["p"] < 0.7             # two pairs of four copy
    assert near(unseen(0.5), 0.125)
    truth = lambda pi: 0.999 if pi > 0.5 else 0.001                                               # the signal of the paper, with the truth known
    lie = copying(watched({(0.9, 0.9, truth(0)): 10}, 100), 0.5); fact = copying(watched({(0.9, 0.9, truth(1)): 10}, 100), 0.5)
    assert lie[0] > 0.999 and fact[0] < 0.7 and fact[1] + fact[2] < lie[1] + lie[2]                                                       # ten shared false values: a copier for sure; ten shared true values say little
    apart = copying(watched({(0.9, 0.9, None): 10}, 100), 0.5); assert apart[0] < 0.1 and apart[1] + apart[2] < 0.01      # ten different values: nothing is copied
    # two layers: the extractors say what an origin says, the origin is right or not
    perfect = lambda w: (w, 1.0)                                                                    # every witness its own origin that is never wrong: the one layer, to the digit
    for T, cp in ((two, None), (two + [("b", "z", 0.9, 1)], lambda w, w0: 1.0 if w == "y" else 0.0), ([("a", "card", 0.97, 1), ("b", "text", 0.9, 1), ("a", "x", 0.8, -1)], None),
                  ([("a", "card", 0.99, 1), ("a", "text", 0.99, 1), ("a", "teacher", CERTAIN, -1), ("b", "text", 0.9, 1)], None), ([("a", "card", 0.99, 1), ("b", "teacher", CERTAIN, 1)], None)):
        for ex in (True, False):
            j0 = judge(T, ex, cp); j1 = judge(T, ex, cp, perfect); assert all(abs(j0[v] - j1[v]) < 1e-12 for v in j0), (T, j0, j1)
    text = lambda w: ("text", 0.99) if w in ("read", "rule", "lead") else ("card", 0.98) if w == "card" else (w, 1.0)
    assert near(judge([("a", "read", 0.9, 1)], source=text)["a"], 0.99 * 0.9 + 0.01 * 0.1)          # one extractor: it read right and the text is right, or neither
    assert near(judge([("a", "lead", CERTAIN, 1)], source=text)["a"], 0.99)                         # an exact extractor: as right as its origin, never certain
    c = 81 / 82; assert near(judge([("a", "read", 0.9, 1), ("a", "rule", 0.9, 1)], source=text)["a"], 0.99 * c + 0.01 * (1 - c))    # two extractors of one text agree: surer of what the text says, no surer that the text is right
    assert judge([("a", "read", 0.999, 1), ("a", "rule", 0.999, 1), ("a", "lead", 0.999, 1)], source=text)["a"] < 0.99                # ... however many of them
    assert near(judge([("a", "lead", CERTAIN, 1), ("a", "card", CERTAIN, 1)], source=text)["a"], 0.99 * 0.98 / (0.99 * 0.98 + 0.01 * 0.02))   # two origins agree: these do add
    j = judge([("a", "lead", CERTAIN, 1), ("b", "card", CERTAIN, 1)], source=text); assert near(j["a"] / j["b"], (0.99 / 0.01) / (0.98 / 0.02))  # two origins differ: the more accurate one wins
    j = judge([("a", "read", 0.97, 1), ("b", "rule", 0.9, 1)], source=text); j0 = judge([("a", "read", 0.97, 1), ("b", "rule", 0.9, 1)])
    assert j["a"] > j["b"] and near(j["a"], 0.99 * j0["a"] + 0.01 * (1 - j0["a"]) / 2) and near(j["b"], 0.99 * j0["b"] + 0.01 * (1 - j0["b"]) / 2) and sum(j.values()) < 1  # one text read in two ways: it says one of them, or neither; a wrong text leaves two states to choose from
    for junk in ([("b", "w1", 0.5, 1)], [("b", "w1", 0.5, 1), ("c", "w2", 0.5, 1), ("d", "w3", 0.5, 1)]):       # values named by witnesses that weigh nothing do not lower what an exact reading of an origin is worth
        assert near(judge([("a", "lead", CERTAIN, 1)] + junk, source=text)["a"], 0.99)
    j = judge([("a", "read", 0.8, 1), ("b", "rule", 0.6, 1), ("c", "card", CERTAIN, 1)], source=text); assert near(sum(j.values()) + (1 - sum(j.values())), 1.0) and j["c"] > j["a"] > j["b"]
    j = judge([("a", "read", 0.5, 1), ("b", None, 0.5, 1)], source=text); assert near(j["a"], 1 / 3) and near(j["b"], 1 / 3)       # a reading that weighs nothing leaves the three states alike, whatever the accuracy of its origin
    j = judge([("a", "read", 0.5, 1), ("b", "w1", 0.5, 1)], source=text); assert near(j["a"], 1 / 3) and near(j["b"], 1 / 3)
    one = lambda T: judge(T, source=text); T = [("a", "read", 0.8, 1), ("b", "rule", 0.6, 1), ("c", "lead", 0.3, 1)]; c = stated(T)
    assert all(near(one(T)[v], trusted(c[v], 0.99, 3)) for v in "abc")                              # one origin alone: its q is the answer, and with "none of them" the q sum to one
    j = judge([("a", "read", 0.9, 1), ("a", "teacher", CERTAIN, -1), ("b", "card", CERTAIN, 1)], source=text); assert j["a"] == 0.0 and near(j["b"], 0.98 / 0.99)   # the teacher is still an observation: "a" is out, and of the two states left the card says "b" (0.98 against 0.01)
    j = judge([("a", "read", 0.9, 1), ("b", "rule", 0.9, 1)], False, None, text); assert near(j["a"], 0.99 * 0.9 + 0.01 * 0.1) and near(j["b"], j["a"])    # a concept of several values: value by value
    j = judge([("a", "lead", CERTAIN, 1), ("a", "card", CERTAIN, 1)], True, lambda w, w0: 1.0 if w == "card" else 0.0, text); assert near(j["a"], 0.99)        # an origin that copies another adds nothing
    # the two layers at random: what must hold for any testimonies
    import random; r = random.Random(7); orgs = {"w1": "A", "w2": "A", "w3": "B", "w4": "B", "w5": "C", "w6": "D"}
    for _ in range(2000):
        T = [(r.choice("abcd"), w, r.choice((0.5, round(r.uniform(0.05, 0.95), 3))), 1 if r.random() < 0.85 else -1) for w in r.sample(sorted(orgs), r.randint(1, 6))]
        T += [(v, None, 0.5, 1) for v in r.sample("abcd", r.randint(0, 2))]; acc = {o: r.choice((1.0, 0.999, 0.99, 0.9, 0.7)) for o in "ABCD"}; ex = r.random() < 0.8
        src = lambda w: (orgs[w], acc[orgs[w]]); j = judge(T, ex, None, src); vs = {t[0] for t in T}
        assert set(j) == vs and all(-1e-12 <= x <= 1 + 1e-12 for x in j.values()) and (not ex or sum(j.values()) <= 1 + 1e-9), (T, j)
        j1 = judge(T, ex, None, lambda w: (orgs[w], 1.0)); j9 = judge(T, ex, None, lambda w: (orgs[w], 1.0 - 1e-9)); j0 = judge(T, ex)
        assert all(abs(j1[v] - j0[v]) < 1e-12 and abs(j9[v] - j0[v]) < 1e-6 for v in vs), (T, j0, j9)            # origins that are never wrong are the one layer, and the two layers come to it without a jump
        if all(t[2] == 0.5 for t in T) and ex: assert all(near(x, 1.0 / (len(vs) + 1)) for x in j.values()), (T, j)     # nothing weighs: the named values and "none of them" stay alike
        t = r.choice([t for t in T if t[1] is not None]); j2 = judge(T + [(t[0], "w0", 0.5, 1)], ex, None, lambda w: src(t[1] if w == "w0" else w))
        assert all(abs(j2[v] - j[v]) < 1e-12 for v in vs), (T, t)                                                 # one more extractor of an origin, whose reading weighs nothing, changes nothing
        if len({orgs[t[1]] for t in T if t[1] is not None}) == 1 and ex:                                           # one origin alone: its q is the answer
            o = orgs[next(t[1] for t in T if t[1] is not None)]
            if acc[o] < 1.0:
                c = settle({**dict.fromkeys(vs, 0.0), **pool(T)[0]}, set(), set(), True); assert all(abs(j[v] - trusted(c[v], acc[o], len(vs))) < 1e-9 for v in vs), (T, j)
    print("belief: the mathematics holds")
if __name__ == "__main__": check()
