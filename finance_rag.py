import math
from collections import Counter

# ================= VECTOR DATABASE ====================  
class FinanceVectorDB:
    def __init__(self):
        self.records = []

    def _text_to_vector(self, text):
        words = text.lower().replace("$", "").replace(",", "").split()
        return Counter(words)

    def _cosine_similarity(self, vec1, vec2):
        intersection = set(vec1.keys()) & set(vec2.keys())
        numerator = sum(vec1[x] * vec2[x] for x in intersection)
        sum1 = sum(v ** 2 for v in vec1.values())
        sum2 = sum(v ** 2 for v in vec2.values())
        denominator = math.sqrt(sum1) * math.sqrt(sum2)
        return numerator / denominator if denominator else 0.0

    def add_record(self, description, amount, category):
        vector = self._text_to_vector(f"{description} {category}")
        self.records.append({
            "description": description,
            "amount": amount,
            "category": category,
            "vector": vector,
            "score": 0.0
        })

    def score_records(self, query):
        query_vec = self._text_to_vector(query)
        scored = []
        for rec in self.records:
            rec_copy = rec.copy()
            rec_copy["score"] = round(self._cosine_similarity(query_vec, rec["vector"]), 4)
            scored.append(rec_copy)
        return scored


def merge_sort(arr, key="score", reverse=False):
    if len(arr) <= 1:
        return arr

    mid = len(arr) // 2
    left = merge_sort(arr[:mid], key=key, reverse=reverse)
    right = merge_sort(arr[mid:], key=key, reverse=reverse)

    return _merge(left, right, key, reverse)

def _merge(left, right, key, reverse):
    result = []
    i = j = 0

    while i < len(left) and j < len(right):
        condition = (left[i][key] >= right[j][key]) if reverse else (left[i][key] <= right[j][key])
        if condition:
            result.append(left[i])
            i += 1
        else:
            result.append(right[j])
            j += 1

    result.extend(left[i:])
    result.extend(right[j:])
    return result


def binary_search_by_amount(sorted_records, target_amount):
    low, high = 0, len(sorted_records) - 1

    while low <= high:
        mid = (low + high) // 2
        mid_val = sorted_records[mid]["amount"]

        if mid_val == target_amount:
            return sorted_records[mid]
        elif mid_val < target_amount:
            low = mid + 1
        else:
            high = mid - 1

    return None


def generate_rag_response(query, top_records, exact_match=None):
    if not top_records or top_records[0]["score"] == 0:
        return f"I couldn't find any financial records matching '{query}'."

    top = top_records[0]
    total = sum(r["amount"] for r in top_records)
    sentences = [
        f"Based on your query about '{query}', the most relevant financial entry is "
        f"'{top['description']}' under {top['category']} for ${top['amount']:.2f} "
        f"(relevance score: {top['score']}).",
        f"Across the top {len(top_records)} matching records, your total spend is ${total:.2f}."
    ]

    if exact_match:
        sentences.append(
            f"Binary search also confirmed an exact transaction match of ${exact_match['amount']:.2f}: "
            f"'{exact_match['description']}' ({exact_match['category']})."
        )

    return " ".join(sentences)


if __name__ == "__main__":
    db = FinanceVectorDB()

    # financial inputs
    db.add_record("Monthly apartment rent payment", 1450.00, "Housing")
    db.add_record("Grocery shopping at HEB", 125.50, "Food")
    db.add_record("Roth IRA index fund contribution", 500.00, "Investing")
    db.add_record("Electric bill utility payment", 95.00, "Utilities")
    db.add_record("Coffee and lunch with team", 28.75, "Food")

    # User asks a question -> Vector DB scores records
    user_query = "How much did I spend on food and groceries?"
    scored_records = db.score_records(user_query)

    # Step 2: Merge Sort ranks records (descending)
    ranked_records = merge_sort(scored_records, key="score", reverse=True)
    top_k = [r for r in ranked_records if r["score"] > 0][:3]

    # Step 3: Merge Sort by amount (ascending) + Binary Search for an exact dollar amount
    sorted_by_amount = merge_sort(db.records, key="amount", reverse=False)
    exact_record = binary_search_by_amount(sorted_by_amount, 125.50)

    # Step 4: RAG System outputs readable sentences
    response = generate_rag_response(user_query, top_k, exact_record)
    print("\n--- AI Finance RAG Output ---")
    print(response)
