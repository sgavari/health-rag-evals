"""Measure retrieval on its own, before blaming the LLM. Run: python evaluate.py"""
import argparse

from data import TOPICS, load_docs
from rag import OpenAIEmbedder, Retriever, TfidfEmbedder, chunk_docs, find_topics

# Text that must appear in a retrieved chunk, per topic and question type.
EVIDENCE = {
    "influenza": ("fever or feeling feverish", "droplets made when people with flu cough",
                  "annual vaccination is recommended", "flu antiviral drugs"),
    "measles": ("rash appears 3 to 5 days", "spreads through the air when an infected person",
                "MMR vaccine", "guide your treatment"),
    "tuberculosis": ("cough that lasts three weeks", "spread through the air from one person",
                     "treating it is the best way to protect", "finish all of your TB medicine"),
    "malaria": ("fever and flu-like illness", "bite of an infective mosquito",
                "Avoid areas with high mosquito activity", "Prescription drugs can treat and cure malaria"),
    "lyme": ("erythema migrans", "infected blacklegged ticks", "prevent tick bites", "few weeks of antibiotics"),
    "diabetes": ("without being noticed", "are 45 or older", "proven lifestyle changes", "healthy eating and being active"),
    "hypertension": ("no signs or symptoms", "high in sodium", "30 minutes a day", "treatment plan"),
    "asthma": ("wheezing, breathlessness", "mold can trigger", "Know your triggers", "controlled with medications"),
}

# (question, topic, text that must appear in a retrieved chunk)
CASES = []
for topic, name, _, _ in TOPICS:
    symptoms, causes, prevention, treatment = EVIDENCE[topic]
    label = name if name.startswith("Lyme") else name.lower()  # keep the proper noun capitalized
    CASES += [
        (f"What are the symptoms of {label}?", topic, symptoms),
        (f"How do people get {label}?", topic, causes),
        (f"How can {label} be prevented?", topic, prevention),
        (f"How is {label} treated?", topic, treatment),
    ]
# No topic named: the filter can't help, so ranking has to do the work.
CASES += [
    ("Which disease do mosquitoes carry?", "malaria", "infective mosquito"),
    ("Which infection comes from a tick bite?", "lyme", "blacklegged ticks"),
    ("Which illness gives you a cough that won't go away for weeks?", "tuberculosis", "cough that lasts three weeks"),
    ("What condition makes people wheeze?", "asthma", "wheezing"),
    ("Which condition often has no warning signs, so people don't know they have it?", "hypertension",
     "do not know they have it"),
    ("Which vaccine protects children from a disease that causes a rash?", "measles", "MMR vaccine"),
]


def has_topic(question):
    return bool(find_topics(question))


def first_hit(chunks, topic, evidence):
    for rank, c in enumerate(chunks, 1):
        if c.topic == topic and evidence in c.text:
            return rank
    return None


def score(retriever, cases, k=3, **options):
    ranks = [first_hit(retriever.search(q, k, **options), lid, ev) for q, lid, ev in cases]
    hit = sum(r is not None for r in ranks) / len(ranks)
    mrr = sum(1 / r for r in ranks if r) / len(ranks)
    return hit, mrr, ranks


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--embedder", choices=["tfidf", "openai"], default="tfidf")
    args.add_argument("--show-misses", action="store_true")
    args = args.parse_args()
    embedder = OpenAIEmbedder if args.embedder == "openai" else TfidfEmbedder
    with_id = [c for c in CASES if has_topic(c[0])]
    without_id = [c for c in CASES if not has_topic(c[0])]

    print(f"{len(with_id)} questions naming a topic, {len(without_id)} without. Embedder: {args.embedder}\n")
    print("| chunk words | mode | filter | hit@3 topic named | MRR topic named | hit@3 no topic |")
    print("|---|---|---|---|---|---|")
    for size, overlap in [(12, 3), (30, 8), (80, 0)]:
        retriever = Retriever(chunk_docs(load_docs(), size, overlap), embedder())
        for mode in ("bm25", "vector", "hybrid"):
            for use_filter in (False, True):
                options = dict(mode=mode, use_filter=use_filter)
                hit, mrr, ranks = score(retriever, with_id, **options)
                hit2, _, ranks2 = score(retriever, without_id, **options)
                print(f"| {size} | {mode} | {'on' if use_filter else 'off'} | {hit:.0%} | {mrr:.2f} | {hit2:.0%} |")
                if args.show_misses:
                    for (q, *_), r in zip(with_id + without_id, ranks + ranks2):
                        if r is None:
                            print(f"    MISS: {q}")
