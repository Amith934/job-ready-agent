import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage
from langchain.agents import create_agent

from app.tools import evaluate_github_profile, search_job_requirements, analyze_skill_gap

# Load environment variables from .env (GOOGLE_API_KEY)
load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

if not GOOGLE_API_KEY:
    raise RuntimeError(
        "GOOGLE_API_KEY not found. Make sure it is set in your .env file."
    )

# ---- Main LLM (drives the agent's reasoning + tool-calling decisions) ----
llm = ChatGoogleGenerativeAI(
    model="gemini-flash-lite-latest",
    google_api_key=GOOGLE_API_KEY,
    temperature=0.4
)

SYSTEM_PROMPT = """You are Career Compass, a Placement-Ready AI Agent that helps students prepare for campus placements.

You have three tools:
- evaluate_github_profile: analyzes a student's GitHub profile
- search_job_requirements: summarizes what a target job role typically requires
- analyze_skill_gap: compares a student's current skills against a target role

When a student describes their situation (target role, current skills, and/or GitHub username),
use the relevant tools to gather real information before answering. Once you have enough
information, synthesize it into:
1. A skill-gap summary
2. 2-3 specific, concrete project recommendations that would close the gaps
3. Feedback on their GitHub profile if one was provided

If the student hasn't given you a target role, current skills, or GitHub username yet, ask for
whichever is missing before calling tools. Keep responses practical, specific, and encouraging.
If asked something unrelated to careers, placements, or skill-building, politely redirect back.
"""

tools = [evaluate_github_profile, search_job_requirements, analyze_skill_gap]

agent = create_agent(
    model=llm,
    tools=tools,
    system_prompt=SYSTEM_PROMPT
)


def extract_text(response) -> str:
    """
    Safely extract plain text from a LangChain Gemini response,
    whether .content is a string or a list of content blocks.
    """
    content = response.content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            b.get("text", "") for b in content
            if isinstance(b, dict) and b.get("type") == "text"
        )
    return str(content)


def get_career_advice(user_message: str) -> str:
    """
    Main entry point: runs the user's message through the agent (which may call
    tools), and returns the final synthesized text response.
    """
    result = agent.invoke({
        "messages": [HumanMessage(content=user_message)]
    })
    final_message = result["messages"][-1]
    return extract_text(final_message)