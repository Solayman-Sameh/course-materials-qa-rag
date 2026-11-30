"""Live smoke evaluation: prints results for human inspection."""
from .config import COURSES, NO_ANSWER
from .rag_chain import RAGChain
from .vector_store import VectorStore, corpus_fingerprint

CASES = [
    ("data_mining", "What is the difference between OLTP and OLAP?", "lecture.pdf", ("transaction", "analyt")),
    ("robotics", "Which command lists available ROS 2 topics?", "reference.csv", ("ros2 topic list",)),
    ("robotics", "What message type represents a simple string?", "study_notes.docx", ("std_msgs/msg/string",)),
    ("artificial_intelligence", "What does epoch mean?", "glossary.txt", ("pass", "dataset")),
    ("artificial_intelligence", "What is overfitting?", "lecture.pdf", ("training", "new data")),
    ("data_mining", "What is the current temperature in Cairo?", None, ()),
]


def main():
    chain = RAGChain(VectorStore.load(fingerprint=corpus_fingerprint()))
    passed = 0
    for key, question, expected, terms in CASES:
        answer = chain.answer(question, COURSES[key])
        ok = (answer.text == NO_ANSWER if expected is None else
              any(source["source"] == expected for source in answer.sources)
              and all(term in answer.text.casefold() for term in terms))
        passed += ok
        print(f"{'PASS' if ok else 'CHECK'} | {question}\n{answer.text}")
        print("Sources:", [(s["source"], s["location"]) for s in answer.sources], flush=True)
    print(f"Answer keyword/source/abstention checks: {passed}/{len(CASES)}. Review answer correctness manually.")


if __name__ == "__main__":
    main()
