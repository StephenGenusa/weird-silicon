# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Trivial baselines the trained font has to beat (all use the font's own tokenizer)."""
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB

from refmodel import tokenize

# A small sentiment lexicon written by hand before looking at any model output: this is
# what a "hand-written keyword FSM" inside a font could reasonably contain.
POSITIVE = """good great best better excellent wonderful amazing awesome brilliant fantastic superb
terrific perfect beautiful lovely charming delightful enjoyable entertaining fun funny hilarious
moving touching powerful masterpiece masterful remarkable impressive stunning gorgeous clever smart
witty fresh original fascinating engaging compelling gripping thrilling love loved loves like liked
enjoy enjoyed recommend recommended worth solid strong fine nice sweet warm heartfelt rich
satisfying memorable winning triumph gem""".split()
NEGATIVE = """bad worst worse awful terrible horrible dreadful poor boring dull bland tedious
tiresome lame weak stupid dumb silly ridiculous mess messy disaster disappointing disappointment
disappointed fails fail failed failure flat lifeless predictable cliched cliche unfunny pointless
waste wasted annoying irritating painful mediocre forgettable shallow hollow empty contrived
clumsy sloppy slow confusing confused ugly cheap hate hated hates unwatchable trash garbage
pretentious tired stale overlong plodding""".split()
NEGATORS = set("not no never nor neither hardly barely isn't wasn't aren't weren't don't doesn't "
               "didn't won't wouldn't can't couldn't shouldn't cannot without lacks lacking".split())


def keyword_predict(texts, negation=False, default=1):
    pos, neg = set(POSITIVE), set(NEGATIVE)
    out = []
    for t in texts:
        score, flip = 0, 0
        for w in tokenize(t):
            if negation and w in NEGATORS:
                flip = 3
                continue
            v = (w in pos) - (w in neg)
            if negation and flip > 0:
                v = -v
                flip -= 1
            score += v
        out.append(default if score == 0 else int(score > 0))
    return np.array(out)


def run_baselines(train, evals, restrict_vocab=None, extra_train=None):
    """evals: {name: [(text, label)]}. Returns ({baseline: {split: accuracy}}, test predictions)."""
    Xtr = [t for t, _ in train]
    ytr = np.array([y for _, y in train])
    res, preds = {}, {}
    test_texts = [t for t, _ in evals["test"]]

    maj = int(ytr.mean() >= 0.5)
    res["majority_class"] = {k: float(np.mean(np.array([y for _, y in v]) == maj)) for k, v in evals.items()}
    for neg in (False, True):
        name = "handwritten_keyword_fsm" + ("_with_negation" if neg else "")
        res[name] = {k: float(np.mean(keyword_predict([t for t, _ in v], neg, maj) == np.array([y for _, y in v])))
                     for k, v in evals.items()}
        preds[name] = keyword_predict(test_texts, neg, maj)
    res["_lexicon_size"] = {"positive": len(set(POSITIVE)), "negative": len(set(NEGATIVE)), "negators": len(NEGATORS)}

    def fit_eval(name, ngram, model, vocab=None):
        cv = CountVectorizer(tokenizer=tokenize, lowercase=False, ngram_range=ngram, binary=True,
                             token_pattern=None, vocabulary=vocab)
        A = cv.fit_transform(Xtr)
        m = model.fit(A, ytr)
        res[name] = {k: float(m.score(cv.transform([t for t, _ in v]), np.array([y for _, y in v])))
                     for k, v in evals.items()}
        res[name]["features"] = int(A.shape[1])
        preds[name] = m.predict(cv.transform(test_texts))

    fit_eval("unigram_naive_bayes", (1, 1), MultinomialNB())
    fit_eval("unigram_logreg", (1, 1), LogisticRegression(C=1.0, max_iter=3000))
    fit_eval("bigram_logreg", (1, 2), LogisticRegression(C=1.0, max_iter=3000))
    if restrict_vocab is not None:
        fit_eval("unigram_logreg_font_vocab", (1, 1), LogisticRegression(C=1.0, max_iter=3000),
                 vocab=sorted(restrict_vocab))
    if extra_train is not None:
        # same extra supervision the student got: teacher-labelled sentences (hard-thresholded)
        texts, probs = extra_train
        cv = CountVectorizer(tokenizer=tokenize, lowercase=False, binary=True, token_pattern=None, min_df=2)
        A = cv.fit_transform(Xtr + list(texts))
        y = np.concatenate([ytr, (np.asarray(probs) > 0.5).astype(int)])
        m = LogisticRegression(C=1.0, max_iter=3000).fit(A, y)
        res["unigram_logreg_plus_teacher_data"] = {
            k: float(m.score(cv.transform([t for t, _ in v]), np.array([y for _, y in v]))) for k, v in evals.items()}
        res["unigram_logreg_plus_teacher_data"]["features"] = int(A.shape[1])
        res["unigram_logreg_plus_teacher_data"]["extra_sentences"] = len(texts)
        preds["unigram_logreg_plus_teacher_data"] = m.predict(cv.transform(test_texts))
    return res, preds
