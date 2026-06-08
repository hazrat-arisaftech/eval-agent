import os
import sys
from pathlib import Path
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field
from pypdf import PdfReader


EVAL_PROMPT = """\
You are evaluating a PDF parsing system.

Original PDF content:
{ground_truth}

Generated markdown:
{prediction}

Evaluate the following criteria and assign a score from 0 to 10 for each:

1. Text extraction accuracy  – How accurately is the raw text captured?
2. Structural preservation   – Are headings, sections, and layout preserved?
3. Table preservation        – Are tables correctly identified and formatted?
4. Semantic preservation     – Is the meaning and context faithfully retained?

For each criterion provide a short reasoning, then give the numeric score.
Finally, compute an overall score as the average of the four scores (rounded to 2 decimal places).

{format_instructions}
"""


class CriterionScore(BaseModel):
    reasoning: str = Field(description="Short explanation for the score")
    score: float = Field(description="Score between 0 and 10", ge=0, le=10)


class EvaluationResult(BaseModel):
    text_extraction_accuracy: CriterionScore = Field(
        description="How accurately raw text is captured"
    )
    structural_preservation: CriterionScore = Field(
        description="How well headings, sections, and layout are preserved"
    )
    table_preservation: CriterionScore = Field(
        description="How accurately tables are identified and formatted"
    )
    semantic_preservation: CriterionScore = Field(
        description="How faithfully meaning and context are retained"
    )
    overall_score: float = Field(
        description="Average of the four criterion scores, rounded to 2 decimal places",
        ge=0,
        le=10,
    )


def get_llm():
    return ChatOpenAI(
        model="glm-5-turbo",
        temperature=0,
        api_key=os.getenv("ZAI_API_KEY"),
        base_url=os.getenv("ZAI_API_BASE_URL"),
    )


def build_eval_agent():
    """Return a runnable chain that evaluates PDF parsing quality."""
    parser = PydanticOutputParser(pydantic_object=EvaluationResult)
    llm = get_llm()
    prompt = ChatPromptTemplate.from_messages(
        [("human", EVAL_PROMPT)]
    ).partial(format_instructions=parser.get_format_instructions())
    return prompt | llm | parser


def evaluate(ground_truth: str, prediction: str) -> EvaluationResult:
    """Evaluate a generated markdown against the original PDF content."""
    agent = build_eval_agent()
    return agent.invoke({"ground_truth": ground_truth, "prediction": prediction})


def _result_to_md(result: EvaluationResult, source_name: str) -> str:
    criteria = [
        ("Text Extraction Accuracy", result.text_extraction_accuracy),
        ("Structural Preservation",  result.structural_preservation),
        ("Table Preservation",       result.table_preservation),
        ("Semantic Preservation",    result.semantic_preservation),
    ]
    lines = [
        f"# PDF Parsing Evaluation Report",
        f"",
        f"**Source:** `{source_name}`  ",
        f"",
        f"| Criterion | Score |",
        f"|-----------|-------|",
    ]
    for name, criterion in criteria:
        lines.append(f"| {name} | {criterion.score}/10 |")
    lines.append(f"| **Overall** | **{result.overall_score}/10** |")
    lines.append("")
    for name, criterion in criteria:
        lines += [
            f"## {name}",
            f"",
            f"**Score:** {criterion.score}/10  ",
            f"**Reasoning:** {criterion.reasoning}",
            f"",
        ]
    return "\n".join(lines)


# def print_result(result: EvaluationResult) -> None:
#     criteria = [
#         ("Text Extraction Accuracy", result.text_extraction_accuracy),
#         ("Structural Preservation",  result.structural_preservation),
#         ("Table Preservation",       result.table_preservation),
#         ("Semantic Preservation",    result.semantic_preservation),
#     ]
#     print("\n===== PDF Parsing Evaluation =====")
#     for name, criterion in criteria:
#         print(f"\n{name}")
#         print(f"  Reasoning : {criterion.reasoning}")
#         print(f"  Score     : {criterion.score}/10")
#     print(f"\nOverall Score: {result.overall_score}/10")
#     print("===================================\n")


def write_result_md(result: EvaluationResult, base_path: Path) -> Path:
    out_path = base_path.with_name(base_path.stem + "_eval_report.md")
    out_path.write_text(_result_to_md(result, base_path.stem), encoding="utf-8")
    return out_path


def read_pdf(path: Path) -> str:
    reader = PdfReader(str(path))
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def load_file_pair(base: str) -> tuple[str, str]:
    """Given a base name (with or without extension), load the .pdf and .md pair."""
    base_path = Path(base).with_suffix("")
    pdf_path = base_path.with_suffix(".pdf")
    md_path  = base_path.with_suffix(".md")

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")
    if not md_path.exists():
        raise FileNotFoundError(f"Markdown not found: {md_path}")
    ground_truth = read_pdf(pdf_path)
    prediction   = md_path.read_text(encoding="utf-8")
    return ground_truth, prediction


def main():
    load_dotenv()

    if len(sys.argv) < 2:
        print("Usage: python main.py <base_name>")
        print("  e.g. python main.py document  (reads document.pdf + document.md)")
        sys.exit(1)

    base_path = Path(sys.argv[1]).with_suffix("")
    ground_truth, prediction = load_file_pair(sys.argv[1])
    result = evaluate(ground_truth, prediction)
    out = write_result_md(result, base_path)
    print(f"Report saved to: {out}")


if __name__ == "__main__":
    main()
