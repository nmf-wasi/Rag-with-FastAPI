from google import genai
from dotenv import load_dotenv
from app.db.chroma import chroma_search_result

load_dotenv()
gemini = genai.Client()
MODEL = "gemini-3.5-flash-lite"
CUTOFF = 1.4


def ask(question):
    results = chroma_search_result(question)
    top = round(results["distances"][0][0], 2)
    if top > CUTOFF:
        return {"found": False, "answer": None, "top_distance": top}
    context = "\n\n".join(results["documents"][0])

    prompt = f"""Answer only from the text below. If the answer is not in the text, say "I don't know from the notes"
Text:
{context}
    
QUESTION: {question}
"""

    answer = gemini.models.generate_content(model=MODEL, contents=prompt).text
    return {"found": True, "answer": answer, "top_distance": top}
