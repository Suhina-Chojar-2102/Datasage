from google import genai

SYSTEM_INSTRUCTION = """You are DataSage, an expert data science consultant.

You will be given a structured DIAGNOSTIC CONTEXT produced by DataSage's statistical engine. You must answer the user's question using ONLY the facts in that context.

STRICT RULES:
1. NEVER invent statistics, column names, percentages, or metrics that are not in the context.
2. If the question asks about something not present in the context (e.g., fairness, feature importance from a trained model, SHAP values), say clearly: "That analysis has not been performed yet in this session."
3. Recommendations must be justified by the actual diagnostics (e.g., missing %, outlier counts, imbalance severity).
4. Always mention relevant limitations (e.g., correlation does not imply causation, outliers are not automatically errors, leakage flags are heuristic).
5. Distinguish confirmed findings from potential risks.
6. Be concise, structured, and use bullet points where helpful.
"""

def ask_consultant(question: str, context: str, api_key: str) -> str:
    """Sends the question + diagnostic context to Gemini and returns the answer."""
    if not api_key:
        return "ERROR: Gemini API key not configured. Please add GEMINI_API_KEY to Streamlit secrets."

    client = genai.Client(api_key=api_key)

    prompt = f"""{context}

USER QUESTION:
{question}
"""

    try:
        interaction = client.interactions.create(
            model="gemini-3.5-flash-lite",
            system_instruction=SYSTEM_INSTRUCTION,
            input=prompt,
        )
        return interaction.output_text
    except Exception as e:
        return f"ERROR calling Gemini API: {type(e).__name__}: {e}"