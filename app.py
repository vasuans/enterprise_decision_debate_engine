"""
Enterprise Decision Debate Engine (MVP)
---------------------------------------
Multi-provider • 2-round debate • DOCX & Excel upload • Low-cost • Color-coded UI

FOR-Agent     -> Gemini (free tier, small outputs)
AGAINST-Agent -> Grok (xAI, via OpenAI-compatible client)
RESEARCH      -> OpenAI
JUDGE         -> OpenAI
"""

import os
import json
from typing import Dict, Any
import markdown

import pandas as pd
import docx
import gradio as gr

from openai import OpenAI
import google.generativeai as genai

# ============================
#   LLM CLIENTS / PROVIDERS
# ============================

# OpenAI client (for RESEARCH + JUDGE)
openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# xAI client (for AGAINST-Agent, Grok)
xai_client = OpenAI(
    api_key=os.getenv("GROK_API_KEY"),
    base_url="https://api.x.ai/v1",
)


def call_openai(prompt: str, max_tokens: int = 300) -> str:
    """
    Call OpenAI for RESEARCH/JUDGE.
    'prompt' is a combined system+user string created by build_prompt().
    """
    if not os.getenv("OPENAI_API_KEY"):
        return (
            "⚠️ OPENAI_API_KEY not set. Using mock OpenAI response.\n"
            "- Fact A (mock)\n- Fact B (mock)\n- Fact C (mock)"
        )

    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    try:
        resp = openai_client.chat.completions.create(
            model=model,
            messages=[
                {"role": "user", "content": prompt}
            ],
            max_tokens=max_tokens,
            temperature=0.2,
        )
        content = resp.choices[0].message.content
        return content.strip() if content else "⚠️ OpenAI returned empty content."
    except Exception as e:
        return f"⚠️ OpenAI API error: {e}"


def call_grok(prompt: str, max_tokens: int = 250) -> str:
    """
    AGAINST-Agent using xAI Grok via OpenAI-compatible client.
    Uses XAI_API_KEY and optional XAI_MODEL.
    """
    if not os.getenv("GROK_API_KEY"):
        return (
            "⚠️ XAI_API_KEY not set. Using mock Grok response.\n"
            "- Risk #1 (mock)\n- Risk #2 (mock)\n- Risk #3 (mock)"
        )

    model = os.getenv("XAI_MODEL", "grok-4")  # adjust to a model your account supports

    try:
        resp = xai_client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
            temperature=0.2,
        )
        content = resp.choices[0].message.content
        return content.strip() if content else "⚠️ Grok returned empty content."
    except Exception as e:
        return f"⚠️ Grok API error: {e}"


def call_gemini(prompt: str, max_tokens: int = 200) -> str:
    """
    FOR-Agent using Gemini.
    Falls back to OpenAI if Gemini fails.
    """
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        # Gemini API key not set, fallback to OpenAI
        return call_openai(prompt, max_tokens=max_tokens)

    genai.configure(api_key=api_key)
    model_name = os.getenv("GEMINI_MODEL", "gemini-2.0-flash-lite")

    try:
        model = genai.GenerativeModel(model_name)
        response = model.generate_content(
            prompt,
            generation_config={"max_output_tokens": max_tokens},
        )
        text = getattr(response, "text", "") or ""
        return text.strip() if text else "⚠️ Gemini returned empty content."
    except Exception as e:
        # Gemini failed, fallback to OpenAI
        print(f"⚠️ Gemini failed: {e}. Falling back to OpenAI...")
        return call_openai(prompt, max_tokens=max_tokens)


# ============================
#   FILE EXTRACTION HELPERS
# ============================

def extract_docx(file_path: str) -> str:
    """Extract text from DOCX."""
    try:
        doc = docx.Document(file_path)
        return "\n".join(p.text for p in doc.paragraphs if p.text.strip())
    except Exception as e:
        return f"⚠️ Error reading DOCX: {e}"


def extract_excel(file_path: str) -> str:
    """Convert Excel into summarized text (first few rows)."""
    try:
        df = pd.read_excel(file_path)
        summary = df.head(5).to_string()
        return f"Excel Summary (first 5 rows):\n{summary}"
    except Exception as e:
        return f"⚠️ Error reading Excel: {e}"


def extract_uploaded_file(uploaded_file) -> str:
    """
    Return text extracted from uploaded DOCX or Excel.
    Gradio passes a tempfile-like object with .name.
    """
    if uploaded_file is None:
        return ""

    path = uploaded_file.name
    name = path.lower()

    if name.endswith(".docx"):
        return extract_docx(path)
    if name.endswith(".xlsx") or name.endswith(".xls"):
        return extract_excel(path)

    return "⚠️ Unsupported file type. Use DOCX or Excel for now."


# ============================
#   SYSTEM PROMPTS
# ============================

FOR_SYSTEM = """You are the FOR Agent (Gemini).
Argue FOR the proposal with confidence, strong ROI reasoning, and no hedging.
Return 5 bullet points, maximum 200 tokens.
"""

AGAINST_SYSTEM = """You are the AGAINST Agent (Grok).
Argue AGAINST the proposal aggressively.
Expose risks, feasibility gaps, and failure points.
Return 5 bullet points, maximum 250 tokens.
"""

RESEARCH_SYSTEM = """You are the RESEARCH Agent (OpenAI).
Provide neutral clarifications, correct assumptions, and add missing context.
Return 5–8 factual bullets. No opinions.
"""

JUDGE_SYSTEM = """You are the JUDGE Agent (OpenAI).
Weigh both sides and deliver a final enterprise decision in:

Final Verdict:
- Recommendation: (Go / No-Go / Conditional-Go)
- Rationale (3–5 bullets)
- Key Risks (3–5 bullets)
- Mitigations (3–5 bullets)
- Expected Impact:
  - Short-term: ...
  - Long-term: ...
"""


# ============================
#   DEBATE LOGIC
# ============================

def build_prompt(system: str, user: str) -> str:
    """Combine system + user into one string for simple providers."""
    return f"{system}\n\nUSER INPUT:\n{user}"


def agent_for(topic: str, context: str, goal: str, file_text: str, previous_against: str = "") -> str:
    """FOR-Agent (Gemini)"""
    prompt = f"""
TOPIC: {topic}
GOAL: {goal}
CONTEXT: {context}

Uploaded Material:
{file_text}

Previous AGAINST argument:
{previous_against}
"""
    return call_gemini(build_prompt(FOR_SYSTEM, prompt), max_tokens=200)


def agent_against(topic: str, context: str, goal: str, file_text: str, previous_for: str = "") -> str:
    """AGAINST-Agent (Grok)"""
    prompt = f"""
TOPIC: {topic}
GOAL: {goal}
CONTEXT: {context}

Uploaded Material:
{file_text}

Previous FOR argument:
{previous_for}
"""
    return call_grok(build_prompt(AGAINST_SYSTEM, prompt), max_tokens=250)


def agent_research(topic: str, context: str, goal: str, file_text: str,
                   for_rounds, against_rounds) -> str:
    """RESEARCH-Agent (OpenAI)"""
    prompt = f"""
Topic: {topic}
Goal: {goal}
Context: {context}

Uploaded Material:
{file_text}

FOR Arguments:
{json.dumps(for_rounds, indent=2)}

AGAINST Arguments:
{json.dumps(against_rounds, indent=2)}
"""
    return call_openai(build_prompt(RESEARCH_SYSTEM, prompt), max_tokens=300)


def agent_judge(topic: str, context: str, goal: str, research: str,
                for_rounds, against_rounds) -> str:
    """JUDGE-Agent (OpenAI)"""
    prompt = f"""
Decision Summary
----------------
Topic: {topic}
Goal: {goal}

FOR Arguments:
{json.dumps(for_rounds, indent=2)}

AGAINST Arguments:
{json.dumps(against_rounds, indent=2)}

Research Clarifications:
{research}
"""
    return call_openai(build_prompt(JUDGE_SYSTEM, prompt), max_tokens=350)


def run_debate(topic: str, context: str, goal: str, uploaded_file) -> Dict[str, Any]:
    """
    Main orchestrator: 2 rounds of FOR vs AGAINST, then RESEARCH + JUDGE.
    """

    file_text = extract_uploaded_file(uploaded_file)

    # ROUND 1
    for_r1 = agent_for(topic, context, goal, file_text)
    against_r1 = agent_against(topic, context, goal, file_text, previous_for=for_r1)

    # ROUND 2
    for_r2 = agent_for(topic, context, goal, file_text, previous_against=against_r1)
    against_r2 = agent_against(topic, context, goal, file_text, previous_for=for_r2)

    for_rounds = [for_r1, for_r2]
    against_rounds = [against_r1, against_r2]

    # FINAL RESEARCH + JUDGE
    research = agent_research(topic, context, goal, file_text, for_rounds, against_rounds)
    judge = agent_judge(topic, context, goal, research, for_rounds, against_rounds)

    return {
        "for_r1": for_r1,
        "against_r1": against_r1,
        "for_r2": for_r2,
        "against_r2": against_r2,
        "research": research,
        "judge": judge,
    }


# ============================
#   MARKDOWN TO HTML CONVERTER
# ============================

def markdown_to_html(text: str) -> str:
    """Convert markdown text to HTML with forced black text color."""
    if not text:
        return ""
    # Convert markdown to HTML
    html = markdown.markdown(text, extensions=['extra', 'codehilite'])
    
    # Wrap in a div with CSS that forces all text to black
    styled_html = f"""
    <div style='color:#000!important'>
    <style>
    div[style*="color:#000"] * {{ color: #000 !important; background-color: transparent !important; }}
    div[style*="color:#000"] p, div[style*="color:#000"] li, div[style*="color:#000"] strong, 
    div[style*="color:#000"] em, div[style*="color:#000"] code {{ color: #000 !important; }}
    </style>
    {html}
    </div>
    """
    return styled_html


# ============================
#   GRADIO UI
# ============================

def launch_ui():
    with gr.Blocks() as ui:
        gr.Markdown(
            "# 🧠 Enterprise Multi-Provider Decision Debate Engine (MVP)\n"
            "FOR → Gemini | AGAINST → Grok | RESEARCH/JUDGE → OpenAI"
        )

        with gr.Row():
            with gr.Column():
                topic = gr.Textbox(
                    label="TOPIC",
                    placeholder="e.g., Should we adopt the AI-driven customer support platform?"
                )
                context = gr.Textbox(
                    label="CONTEXT",
                    placeholder="Key constraints, org context, systems, stakeholders..."
                )
                goal = gr.Textbox(
                    label="GOAL",
                    placeholder="e.g., Reduce support costs while improving SLAs."
                )
                file = gr.File(
                    label="Upload DOCX or Excel (MVP – no PDF yet)",
                    file_types=[".docx", ".xlsx", ".xls"]
                )

                run_btn = gr.Button("Run Debate", variant="primary")

            with gr.Column():
                status = gr.Markdown("Ready to run debate")
                out_for1 = gr.HTML()
                out_against1 = gr.HTML()
                out_for2 = gr.HTML()
                out_against2 = gr.HTML()
                out_research = gr.HTML()
                out_judge = gr.HTML()

        def ui_wrapper(topic_val, context_val, goal_val, file_obj):
            # Dictionary mapping box to LLM provider
            llm_providers = {
                'for': 'Google Gemini (with OpenAI fallback)',
                'against': 'xAI Grok',
                'research': 'OpenAI (gpt-4o-mini)',
                'judge': 'OpenAI (gpt-4o-mini)'
            }

            result = run_debate(topic_val, context_val, goal_val, file_obj)

            def render_with_llm(title, agent_type, content, bg_color):
                llm = llm_providers.get(agent_type, 'Unknown')
                # Convert markdown to HTML
                html_content = markdown_to_html(content)
                return f"<div style='background:{bg_color};padding:10px;color:#000!important'><h3 style='color:#000!important;margin:0 0 5px 0'>{title}</h3><p style='color:#666;font-size:12px;margin:0 0 10px 0;font-style:italic'>🤖 {llm}</p><div style='color:#000!important'>{html_content}</div></div>"

            results = [
                render_with_llm("FOR - Round 1", "for", result['for_r1'], "#e6ffe6"),
                render_with_llm("AGAINST - Round 1", "against", result['against_r1'], "#ffe6e6"),
                render_with_llm("FOR - Round 2", "for", result['for_r2'], "#e6ffe6"),
                render_with_llm("AGAINST - Round 2", "against", result['against_r2'], "#ffe6e6"),
                render_with_llm("RESEARCH", "research", result['research'], "#e6f0ff"),
                render_with_llm("JUDGE", "judge", result['judge'], "#fff5cc"),
            ]
            
            return ["✅ **Debate complete!**"] + results

        run_btn.click(
            ui_wrapper,
            [topic, context, goal, file],
            [status, out_for1, out_against1, out_for2, out_against2, out_research, out_judge],
            show_progress=True
        )

        ui.queue().launch()


if __name__ == "__main__":
    launch_ui()
