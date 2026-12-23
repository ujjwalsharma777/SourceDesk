from rag import Index, samples, answer

cases = [
    ("Where does the team meet for the field trial?", "east gate"),
    ("What happens if it rains?", "Lab C"),
    ("At what battery level should we head back?", "25 percent"),
    ("How quickly must footage be archived?", "24 hours"),
    ("When do I submit travel receipts?", "seven calendar"),
    ("Who authorizes expensive equipment orders?", "200 credits"),
    ("How many navigation tests must pass?", "50 consecutive"),
    ("How long do we retain navigation logs?", "90 days"),
    ("What is the backup venue for bad weather?", "Lab C"),
    ("How much can each traveler spend?", "85 credits"),
    ("What is the video frame rate?", "30 frames"),
    ("Who gives final software signoff?", "Maya"),
]
idx = Index(samples())
for mode in ("Keyword", "Semantic", "Hybrid"):
    ranks = []
    for question, expected in cases:
        hits = idx.search(question, mode)
        ranks.append(next((i for i, h in enumerate(hits, 1) if expected in h["text"]), 0))
    print(mode, ranks, "Top 1", ranks.count(1), "Top 3", sum(map(bool, ranks)), "of", len(cases))
for question in [cases[2][0], "Who is the company CEO?"]:
    print(question, answer(question, idx.search(question)))

