"""Ollama Explorer: four experiments with a local LLM.

Before running:
    ollama serve
    ollama pull llama3.2:1b

Then:
    python ollama_explorer.py
"""

import os
import time

import requests

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")  # set OLLAMA_URL to use Ollama on another computer
MODEL = "llama3.2:1b"  # change this if you pulled a different model


def check_ollama():
    """Returns True if Ollama is running and the model is pulled."""
    try:
        r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=5)
        models = [m["name"] for m in r.json().get("models", [])]
    except requests.exceptions.RequestException:
        print("Ollama is not running. Start it with: ollama serve")
        return False
    if MODEL not in models:
        print(f"Model {MODEL} not found. Pull it with: ollama pull {MODEL}")
        print(f"Models available: {models}")
        return False
    print(f"Ollama is running with {MODEL}\n")
    return True


def generate(prompt, system=None, temperature=None):
    """Sends one chat request to Ollama.

    Returns (response_text, seconds_taken).
    """
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    payload = {"model": MODEL, "messages": messages, "stream": False}
    if temperature is not None:
        payload["options"] = {"temperature": temperature}

    start = time.time()
    response = requests.post(f"{OLLAMA_URL}/api/chat", json=payload, timeout=120)
    response.raise_for_status()
    seconds = time.time() - start

    return response.json()["message"]["content"].strip(), seconds


def show(label, text, seconds):
    """Prints one response with its time and length."""
    print(f"--- {label} ({seconds:.2f}s, {len(text.split())} words) ---")
    print(text)
    print()


def looks_like_refusal(text):
    """Rough check for whether the model said the answer isn't in the context."""
    phrases = ["not mentioned", "not provided", "does not", "doesn't", "no information",
               "not in the context", "cannot answer", "can't answer", "not able to",
               "does not contain", "isn't mentioned", "not specified", "unable to"]
    lower = text.lower()
    return any(p in lower for p in phrases)


# ---------- Experiment 1: same question, different system prompts ----------
def experiment_1():
    print("=" * 60)
    print("EXPERIMENT 1: Same question, different system prompts")
    print("=" * 60)
    question = "What is an API?"
    prompts = [
        ("No system prompt", None),
        ("Explain like I'm 5", "Explain like I'm 5 years old."),
        ("Senior architect", "You are a senior software architect. Be technical and precise."),
    ]
    rows = []
    for label, system in prompts:
        text, seconds = generate(question, system=system)
        show(label, text, seconds)
        rows.append((label, len(text.split()), seconds))

    print("Comparison:")
    for label, words, seconds in rows:
        print(f"  {label:<20} {words:>4} words  {seconds:.2f}s")
    print()


# ---------- Experiment 2: RAG-style context grounding ----------
def experiment_2():
    print("=" * 60)
    print("EXPERIMENT 2: Answering only from context")
    print("=" * 60)
    context = (
        "Streamlit re-runs the whole Python script from top to bottom every time the user "
        "clicks a button or changes a widget. Because of this, normal variables reset on "
        "every interaction. st.session_state is used to keep values between re-runs, such "
        "as a counter, a list of chat messages, or a login token."
    )
    system = (
        "Answer the question using ONLY the context below. If the answer is not in the "
        "context, say that the context does not contain that information.\n\n"
        f"CONTEXT:\n{context}"
    )
    questions = [
        ("Answerable", "Why do variables reset in Streamlit?"),
        ("Not answerable", "How do I deploy a Streamlit app to the cloud?"),
    ]
    for label, question in questions:
        text, seconds = generate(question, system=system)
        show(f"{label}: {question}", text, seconds)
        print(f"Model said the context doesn't cover it: {'yes' if looks_like_refusal(text) else 'no'}\n")


# ---------- Experiment 3: response timing ----------
def experiment_3():
    print("=" * 60)
    print("EXPERIMENT 3: Response time by question length")
    print("=" * 60)
    questions = [
        ("Short (5 words)", "What is a Python list?"),
        ("Medium (~20 words)", "Can you explain the difference between a Python list and a "
                              "tuple, and when I should use each one in my code?"),
        ("Long (~50 words)", "I am building a FastAPI application that stores tasks for each "
                            "user in a SQLite database. Users log in with a JWT token. Can you "
                            "explain how the token gets checked on every request, what happens "
                            "when it expires, and how I should organize my routes and database "
                            "models so the project stays easy to maintain?"),
    ]
    rows = []
    for label, question in questions:
        text, seconds = generate(question)
        rows.append((label, len(question.split()), len(text.split()), seconds))

    print(f"{'Question':<20} {'Q words':>8} {'Answer words':>13} {'Time':>8}")
    for label, q_words, a_words, seconds in rows:
        print(f"{label:<20} {q_words:>8} {a_words:>13} {seconds:>7.2f}s")
    print()


# ---------- Experiment 4: temperature ----------
def experiment_4():
    print("=" * 60)
    print("EXPERIMENT 4: Temperature 0.1 vs 1.0")
    print("=" * 60)
    prompt = "Give me a one-sentence name idea and tagline for a study app."
    for temperature in (0.1, 1.0):
        first, t1 = generate(prompt, temperature=temperature)
        second, t2 = generate(prompt, temperature=temperature)
        show(f"temperature {temperature}, run 1", first, t1)
        show(f"temperature {temperature}, run 2", second, t2)
        same = "identical" if first == second else "different"
        print(f"Temperature {temperature}: the two runs were {same}\n")


if __name__ == "__main__":
    if check_ollama():
        experiment_1()
        experiment_2()
        experiment_3()
        experiment_4()


# ---------- What I observed (llama3.2:1b on my Mac, full output in output.txt) ----------
#
# Experiment 1 - system prompts:
#   The system prompt changed the style much more than the facts. "Explain like I'm 5"
#   used a toy box and a magic friend (254 words). "Senior architect" added endpoints,
#   loose coupling, REST, SOAP, GraphQL and gRPC (345 words, the longest). With no system
#   prompt it landed in between (301 words). None of them were short, because none of the
#   prompts asked for a length.
#
# Experiment 2 - context grounding:
#   For the question the context could not answer (deploying to the cloud), the model
#   correctly said the context did not contain that information, and it took only 0.26s.
#   For the answerable question it used the context, but it got the reason partly wrong:
#   it said session_state is why values are lost, when the context says variables reset
#   because the script re-runs. Even with the right context, a 1B model can misread it.
#
# Experiment 3 - timing:
#   Time followed the length of the answer more than the length of the question:
#   5.0s for 268 words, 7.3s for 359 words, 22.2s for 846 words. Most of the time is
#   spent generating the output, so asking for shorter answers makes responses faster.
#
# Experiment 4 - temperature:
#   At 0.1 the two runs were still not identical, but they had the same structure and the
#   same closing sentence. At 1.0 the names and wording changed more (FocusFlow vs Lumina).
#   Low temperature makes answers more consistent, not perfectly the same every time.
