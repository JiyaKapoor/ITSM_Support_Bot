"""LangSmith RAG Evaluation suite following docs.langchain.com/langsmith/evaluate-rag-tutorial.

Evaluates both retrieval and generation across the 4 LangSmith RAG metrics:
1. correctness         (Response vs. Reference Answer)
2. relevance           (Response vs. Input)
3. groundedness        (Response vs. Retrieved Documents)
4. retrieval_relevance (Retrieved Docs vs. Input)
"""

from __future__ import annotations

import asyncio
import json
import os
import selectors
import sys
from pathlib import Path
from typing import Annotated, Any

from dotenv import load_dotenv
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI
from langsmith import Client
from pydantic import BaseModel, Field

from src.rag.retriever import retrieve_chunks

load_dotenv()

DATASET_NAME = os.environ.get("LANGSMITH_RAG_DATASET", "ITSM Support RAG Eval")
DEFAULT_DATASET_PATH = Path("eval/golden_dataset.json")


_llm_lock = asyncio.Lock()


def _build_llm(model_override: str | None = None) -> BaseChatModel:
    """Select OpenAI if OPENAI_API_KEY is set, otherwise Gemini via GOOGLE_API_KEY."""
    if os.environ.get("OPENAI_API_KEY", "").strip():
        return ChatOpenAI(
            model=model_override or os.environ.get("RAG_EVAL_MODEL", "gpt-4o-mini"),
            temperature=0,
            max_retries=6,
        )
    if os.environ.get("GOOGLE_API_KEY", "").strip():
        return ChatGoogleGenerativeAI(
            model=model_override or os.environ.get("RAG_EVAL_MODEL", "gemini-3.5-flash-lite"),
            temperature=0,
            max_retries=6,
        )
    raise RuntimeError("Set either GOOGLE_API_KEY or OPENAI_API_KEY in .env to run RAG evaluation.")


async def _ainvoke_paced(runnable: Any, messages: list[Any]) -> Any:
    """Serialize and lightly pace LLM calls."""
    async with _llm_lock:
        result = await runnable.ainvoke(messages)
        await asyncio.sleep(0.5)
        return result


# ---------------------------------------------------------------------------
# 1. Target RAG Application (matches LangSmith evaluate-rag-tutorial contract)
# ---------------------------------------------------------------------------
async def rag_bot(inputs: dict[str, Any]) -> dict[str, Any]:
    """Retrieve KB chunks and generate a grounded answer for a test question."""
    question = inputs["question"]
    chunks, top_score = await retrieve_chunks(question)
    docs_text = [c.content for c in chunks]
    joined_docs = "\n\n---\n\n".join(docs_text) if docs_text else "No documents retrieved."

    llm = _build_llm()
    system_prompt = (
        "You are an ITSM technical support assistant. Answer the user's question "
        "strictly using ONLY the retrieved context below. If the context does not "
        "contain the answer, say so clearly and recommend escalating to IT.\n\n"
        f"Retrieved Context (top_confidence={top_score:.2f}):\n{joined_docs}"
    )
    response = await _ainvoke_paced(llm, [SystemMessage(content=system_prompt), HumanMessage(content=question)])
    return {
        "answer": str(response.content),
        "documents": docs_text,
    }


# ---------------------------------------------------------------------------
# 2. Structured Judge Schemas & 4 LangSmith Evaluators
# ---------------------------------------------------------------------------
class CorrectnessGrade(BaseModel):
    explanation: Annotated[str, Field(description="Reasoning for the grade")]
    correct: Annotated[bool, Field(description="True if the answer is factually accurate vs reference")]


class RelevanceGrade(BaseModel):
    explanation: Annotated[str, Field(description="Reasoning for the grade")]
    relevant: Annotated[bool, Field(description="True if the answer addresses the user's question")]


class GroundedGrade(BaseModel):
    explanation: Annotated[str, Field(description="Reasoning for the grade")]
    grounded: Annotated[bool, Field(description="True if every claim is supported by retrieved docs")]


class RetrievalRelevanceGrade(BaseModel):
    explanation: Annotated[str, Field(description="Reasoning for the grade")]
    relevant: Annotated[bool, Field(description="True if retrieved docs are pertinent to the question")]


_CORRECTNESS_INSTRUCTIONS = """You are a teacher grading a quiz.
You will be given a QUESTION, the GROUND TRUTH (correct) ANSWER, and the STUDENT ANSWER.
Grade whether the STUDENT ANSWER is factually accurate relative to the GROUND TRUTH ANSWER.
Do not penalize extra helpful detail if it does not contradict the ground truth."""

_RELEVANCE_INSTRUCTIONS = """You are a teacher grading a quiz.
You will be given a QUESTION and a STUDENT ANSWER.
Grade whether the STUDENT ANSWER directly addresses and helps answer the QUESTION without drifting off-topic."""

_GROUNDEDNESS_INSTRUCTIONS = """You are a teacher grading a quiz.
You will be given FACTS (retrieved documents) and a STUDENT ANSWER.
Grade whether every factual claim in the STUDENT ANSWER is supported by the FACTS.
If the answer introduces unsupported troubleshooting steps or facts not in FACTS, mark grounded=False."""

_RETRIEVAL_RELEVANCE_INSTRUCTIONS = """You are a teacher grading a quiz.
You will be given a QUESTION and a set of RETRIEVED FACTS.
Grade whether the RETRIEVED FACTS are pertinent and useful for answering the QUESTION."""


async def correctness(
    inputs: dict[str, Any],
    outputs: dict[str, Any],
    reference_outputs: dict[str, Any],
) -> dict[str, Any]:
    """Metric 1: Correctness (Response vs. Reference Answer)."""
    judge = _build_llm().with_structured_output(CorrectnessGrade)
    prompt = (
        f"QUESTION: {inputs['question']}\n"
        f"GROUND TRUTH ANSWER: {reference_outputs['answer']}\n"
        f"STUDENT ANSWER: {outputs['answer']}"
    )
    grade: CorrectnessGrade = await _ainvoke_paced(
        judge, [SystemMessage(content=_CORRECTNESS_INSTRUCTIONS), HumanMessage(content=prompt)]
    )
    return {"key": "correctness", "score": int(grade.correct), "comment": grade.explanation}


async def relevance(inputs: dict[str, Any], outputs: dict[str, Any]) -> dict[str, Any]:
    """Metric 2: Relevance (Response vs. Input)."""
    judge = _build_llm().with_structured_output(RelevanceGrade)
    prompt = f"QUESTION: {inputs['question']}\nSTUDENT ANSWER: {outputs['answer']}"
    grade: RelevanceGrade = await _ainvoke_paced(
        judge, [SystemMessage(content=_RELEVANCE_INSTRUCTIONS), HumanMessage(content=prompt)]
    )
    return {"key": "relevance", "score": int(grade.relevant), "comment": grade.explanation}


async def groundedness(inputs: dict[str, Any], outputs: dict[str, Any]) -> dict[str, Any]:
    """Metric 3: Groundedness (Response vs. Retrieved Documents)."""
    judge = _build_llm().with_structured_output(GroundedGrade)
    facts = "\n\n---\n\n".join(outputs.get("documents", []))
    prompt = f"FACTS:\n{facts}\n\nSTUDENT ANSWER: {outputs['answer']}"
    grade: GroundedGrade = await _ainvoke_paced(
        judge, [SystemMessage(content=_GROUNDEDNESS_INSTRUCTIONS), HumanMessage(content=prompt)]
    )
    return {"key": "groundedness", "score": int(grade.grounded), "comment": grade.explanation}


async def retrieval_relevance(inputs: dict[str, Any], outputs: dict[str, Any]) -> dict[str, Any]:
    """Metric 4: Retrieval Relevance (Retrieved Docs vs. Input)."""
    judge = _build_llm().with_structured_output(RetrievalRelevanceGrade)
    facts = "\n\n---\n\n".join(outputs.get("documents", []))
    prompt = f"QUESTION: {inputs['question']}\n\nRETRIEVED FACTS:\n{facts}"
    grade: RetrievalRelevanceGrade = await _ainvoke_paced(
        judge, [SystemMessage(content=_RETRIEVAL_RELEVANCE_INSTRUCTIONS), HumanMessage(content=prompt)]
    )
    return {"key": "retrieval_relevance", "score": int(grade.relevant), "comment": grade.explanation}


# ---------------------------------------------------------------------------
# 3. Dataset Sync & Experiment Runner
# ---------------------------------------------------------------------------
def ensure_langsmith_dataset(client: Client, dataset_path: Path) -> str:
    """Create or reuse the LangSmith dataset from a local JSON file."""
    examples = json.loads(dataset_path.read_text(encoding="utf-8"))
    if client.has_dataset(dataset_name=DATASET_NAME):
        return DATASET_NAME

    dataset = client.create_dataset(
        dataset_name=DATASET_NAME,
        description="ITSM Support Bot RAG evaluation dataset",
    )
    client.create_examples(
        inputs=[ex["inputs"] for ex in examples],
        outputs=[ex["outputs"] for ex in examples],
        dataset_id=dataset.id,
    )
    return DATASET_NAME


async def run_evaluation(dataset_path: Path = DEFAULT_DATASET_PATH) -> Any:
    """Run LangSmith aevaluate across all 4 RAG evaluators."""
    if not os.environ.get("LANGSMITH_API_KEY", "").strip():
        raise RuntimeError("LANGSMITH_API_KEY must be set in .env to run LangSmith evaluation.")

    client = Client()
    dataset_name = ensure_langsmith_dataset(client, dataset_path)
    return await client.aevaluate(
        rag_bot,
        data=dataset_name,
        evaluators=[correctness, groundedness, relevance, retrieval_relevance],
        experiment_prefix="itsm-rag",
        max_concurrency=1,
    )


def main() -> None:
    if sys.platform == "win32":
        results = asyncio.run(
            run_evaluation(),
            loop_factory=lambda: asyncio.SelectorEventLoop(selectors.SelectSelector()),
        )
    else:
        results = asyncio.run(run_evaluation())
    print(f"LangSmith evaluation complete: {results.experiment_name}")


if __name__ == "__main__":
    main()
