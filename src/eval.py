"""
Evaluate RETRIEVAL quality separately from generation quality.
This is the piece most quick RAG demos skip — and the piece that shows you
understand RAG isn't just "call an LLM with some context stapled on."

We use a small hand-labeled set of (question -> expected source doc) pairs
and measure Recall@k and Mean Reciprocal Rank (MRR).
"""
from rag import retrieve

# Each entry: the question, and which source file SHOULD be retrieved for it.
# Filenames match corpus/ — one novel or short story per file.
EVAL_SET = [
    {"question": "How did Sherlock Holmes and Watson first meet?", "expected_source": "001_Study_in_Scarlet.txt"},
    {"question": "What is the significance of the word RACHE written in blood?", "expected_source": "001_Study_in_Scarlet.txt"},
    {"question": "What treasure is at the center of the Sign of Four?", "expected_source": "002_Sign_of_Four.txt"},
    {"question": "Who is Irene Adler and why does Holmes call her 'the woman'?", "expected_source": "003_ASH_01_Scandal_In_Bohemia.txt"},
    {"question": "What was the Red-Headed League scheme really about?", "expected_source": "004_ASH_02_Red_Headed_League.txt"},
    {"question": "What clues does Holmes read from a battered hat in the Blue Carbuncle case?", "expected_source": "009_ASH_07_Blue_Carbuncle.txt"},
    {"question": "How does Holmes catch the killer using a speckled band?", "expected_source": "010_ASH_08_Speckled_Band.txt"},
    {"question": "What happens to Holmes at the Reichenbach Falls?", "expected_source": "026_MSH_12_Final_Problem.txt"},
    {"question": "How does Holmes fake his own death and return in the Empty House?", "expected_source": "029_RSH_01_Empty_House.txt"},
    {"question": "What is the legend of the supernatural hound haunting the Baskerville family?", "expected_source": "028_Hound_of_theBaskervilles.txt"},
    {"question": "What secret society is involved in the Valley of Fear?", "expected_source": "048_Valley_of_Fear.txt"},
    {"question": "What happens to Holmes when he pretends to be dying of a tropical disease?", "expected_source": "047_HLB_6_Dying_Detective.txt"},
]


def evaluate(k: int = 4):
    hits_at_k = 0
    reciprocal_ranks = []

    print(f"{'Question':<55} {'Expected':<20} {'Hit@' + str(k):<8} Rank")
    print("-" * 95)

    for item in EVAL_SET:
        retrieved = retrieve(item["question"], k=k)
        sources = [r["chunk"].source for r in retrieved]

        hit = item["expected_source"] in sources
        hits_at_k += int(hit)

        rank = sources.index(item["expected_source"]) + 1 if hit else None
        reciprocal_ranks.append(1 / rank if rank else 0)

        print(f"{item['question']:<55} {item['expected_source']:<20} {str(hit):<8} {rank or '-'}")

    recall_at_k = hits_at_k / len(EVAL_SET)
    mrr = sum(reciprocal_ranks) / len(reciprocal_ranks)

    print("-" * 95)
    print(f"Recall@{k}: {recall_at_k:.2%}   MRR: {mrr:.3f}   (n={len(EVAL_SET)} queries)")
    return {"recall_at_k": recall_at_k, "mrr": mrr, "k": k}


if __name__ == "__main__":
    evaluate()
