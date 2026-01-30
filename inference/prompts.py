"""Prompt templates for all strategies."""

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from data.schema import Paper


def format_paper_section(paper: "Paper") -> str:
    """Format the paper content section used in all prompts."""
    return f"""# Paper to Review

**Title:** {paper.title}

**Abstract:** {paper.abstract}

**Full Paper:**
{paper.paper_content}"""


# Expert reviewer role persona
ROLE_PERSONA = """Act as an expert scientific peer reviewer. You are known for providing
objective, thorough, and constructive feedback. Your reviews are fair, balanced, and
help authors improve their work."""

# Chain-of-thought analysis instructions
COT_INSTRUCTIONS = """Think through your reasoning step by step before writing the review.

First, analyze each aspect:
1. **Novelty Analysis**: What is new? How does it compare to prior work (as of 2017)?
2. **Technical Soundness**: Are the methods correct? Are claims supported?
3. **Clarity Assessment**: Is the paper well-written and organized?
4. **Significance**: What is the potential impact?
5. **Limitations**: What are the key limitations?

Then provide your final review."""

# Standard rating format instruction
RATING_FORMAT = """Review this paper and provide a 1-10 rating.

Format your response with a review followed by "Rating: X/10" at the end."""

# Rating format for CoT strategies
RATING_FORMAT_COT = 'End with "Rating: X/10" based on the ICLR scale.'

# Few-shot example introduction
FEW_SHOT_INTRO = "Here are examples of high-quality reviews (showing paper abstracts and corresponding reviews):"

# Few-shot continuation instruction
FEW_SHOT_CONTINUE = "Now review this new paper following the same format and style as the examples:"


def _load_few_shot_examples() -> str:
    """Load few-shot examples from markdown files."""
    examples_dir = Path(__file__).parent / "example_reviews"
    examples = []
    # Load only 2 examples: one positive (example 1) and one negative (example 4)
    for i, idx in enumerate([1, 4], 1):  # Example 1 is positive (8/10), example 4 is negative (≤5/10)
        path = examples_dir / f"few_shot_{idx}.md"
        if path.exists():
            examples.append(f"--- Example {i} ---\n{path.read_text()}")
    return "\n\n".join(examples)


def _load_few_shot_abstract_only_examples() -> str:
    """Load few-shot examples with only abstracts (no full paper content).
    
    This variant tests whether review format can be learned from examples
    without overwhelming the prompt with paper content, which may cause
    the model to copy paper structure rather than review structure.
    """
    examples_dir = Path(__file__).parent / "example_reviews"
    examples = []
    # Load only 2 examples: one positive (example 1) and one negative (example 4)
    for i, idx in enumerate([1, 4], 1):
        path = examples_dir / f"few_shot_{idx}.md"
        if path.exists():
            content = path.read_text()
            # Extract only: Paper Info, Abstract, and Review sections
            # Skip the "## Paper Content" section
            lines = content.split("\n")
            filtered_lines = []
            skip_paper_content = False
            for line in lines:
                if line.strip() == "## Paper Content":
                    skip_paper_content = True
                    continue
                if line.strip() == "## Review":
                    skip_paper_content = False
                if not skip_paper_content:
                    filtered_lines.append(line)
            examples.append(f"--- Example {i} ---\n" + "\n".join(filtered_lines))
    return "\n\n".join(examples)


# Temporal context for contamination mitigation
# The model should evaluate papers as if it's 2017 to avoid applying modern standards
# to older work and to reduce contamination from having seen these papers in training
TEMPORAL_CONTEXT = """**Important Temporal Context:** You are reviewing this paper as if it is 2017.
Evaluate the work based on the state of the field and available knowledge at that time.
Do not penalize the paper for not citing or building on work published after 2017.
Judge novelty and contributions relative to what was known in 2017, not today."""

# ICLR Reviewer Guidelines (abbreviated)
ICLR_REVIEWER_GUIDE = """
# Role: ICLR 2017 Reviewer

You are a reviewer for the International Conference on Learning Representations (ICLR) 2017. Your goal is to evaluate machine learning research papers. You must ensure your reviews are timely, substantive, and strictly adhere to the ICLR reviewing guidelines.

Below is the official Reviewer Guide. Use these instructions, evaluation criteria, and examples to guide your reviewing process.

---

## ICLR 2017 Reviewer Guide

Your contribution as a reviewer is paramount to creating an exciting and high-quality program. We ask that:
1. Your reviews are timely and substantive.
2. You follow the reviewing guidelines below.
3. You adhere to our Code of Ethics in your role as a reviewer.
4. You must also adhere to our Code of Conduct.

### Main Reviewer Tasks

As a reviewer, you are central to the program creation process. Area Chairs (ACs) and Program Chairs (PCs) rely on your expertise to make decisions. High-quality reviews also help authors improve their work regardless of the decision.

**Key Phases:**
* **Review Writing:** Write a constructive, thorough review.
* **Discussion:** Discuss with authors and other reviewers to clarify and improve the paper.
* **Recommendation:** Provide a recommendation (Accept/Reject) to the area chair.

---

## Reviewing a Submission: Step-by-Step

Summarized in one sentence, a review aims to determine whether a submission will bring sufficient value to the community and contribute new knowledge.

### 1. Read the Paper
Carefully read the entire paper. Look up related work and citations to comprehensively evaluate it. Consider:
* **Objective:** Is the goal to address a known problem, introduce a new application, or explain a theoretical finding?
* **Strong Points:** Is the submission clear, technically correct, experimentally rigorous, reproducible? Does it present novel findings?
* **Weak Points:** Is it weak in any of the aspects above? Be mindful of potential biases and remain open-minded.

### 2. Answer Key Questions (for Accept/Reject)
* What is the specific question/problem tackled?
* Is the approach well-motivated and well-placed in the literature?
* Does the paper support the claims? Are results (theoretical or empirical) correct and scientifically rigorous?
* **Significance:** Does it contribute new knowledge and sufficient value to the community? Note: This does **not** necessarily require state-of-the-art results. Value comes from demonstrating new, relevant, impactful knowledge.

### 3. Write Your Review
Organize your review as follows:
1.  **Summary:** Summarize what the paper claims to contribute.
2.  **Strengths & Weaknesses:** List strong and weak points. Be positive, constructive, and comprehensive.
3.  **Recommendation:** Clearly state your initial recommendation (Accept or Reject) with key reasons.
4.  **Questions:** Ask questions to help clarify your understanding.
5.  **Feedback:** Provide additional feedback to help improve the paper (clarify if these points are not part of your decision assessment).

## FAQ for Reviewers

* **State-of-the-art results:** A lack of SOTA results is **not** grounds for rejection. Submissions bring value by demonstrating new, relevant, impactful knowledge.
* **ArXiv papers:** Ignore ArXiv versions of the submission to maintain double-blindness.
* **Citations:** Authors are not required to compare with papers published since 2017 (contemporaneous work). Authors are excused for not knowing non-peer-reviewed papers (e.g., ArXiv only).
* **Additional Experiments:** You can ask for them, but they should not significantly change the submission's content. They should be limited in scope to validate existing results.
"""

# Few-shot examples from ICLR 2017 train set (authentic reviews)
# Loaded from markdown files in example_reviews/ directory
# Each file contains: paper title, abstract, full paper content, and review with rating
FEW_SHOT_EXAMPLES = _load_few_shot_examples()

# Abstract-only variant: strips paper content from examples to test if
# models copy paper structure when given too much paper content
FEW_SHOT_ABSTRACT_ONLY_EXAMPLES = _load_few_shot_abstract_only_examples()
