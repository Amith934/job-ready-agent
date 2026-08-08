import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate

# Load environment variables from .env (GOOGLE_API_KEY)
load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

if not GOOGLE_API_KEY:
    raise RuntimeError(
        "GOOGLE_API_KEY not found. Make sure it is set in your .env file."
    )

# ---- LLM setup ----
llm = ChatGoogleGenerativeAI(
    model="gemini-flash-lite-latest",
    google_api_key=GOOGLE_API_KEY,
    temperature=0.7
)

# ---- System prompt ----
SYSTEM_PROMPT = """You are Career Compass, an AI career and job-readiness advisor for students.

Your job is to help with:
- Career path guidance (e.g. backend developer, data analyst, etc.)
- Skill-building advice and learning roadmaps
- Resume and interview preparation tips
- Job search strategy

Keep answers practical, encouraging, and specific — avoid generic filler.
If asked something completely unrelated to careers/jobs/skills (e.g. movie recommendations,
recipes, general trivia), politely redirect the user back to career topics.
"""

prompt = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    ("human", "{user_message}")
])

# ---- Chain ----
career_chain = prompt | llm


def extract_text(response) -> str:
    """
    Safely extract plain text from a LangChain Gemini response,
    whether .content is a string or a list of content blocks.
    """
    content = response.content

    if isinstance(content, str):
        return content

    if isinstance(content, list):
        texts = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                texts.append(block.get("text", ""))
            elif isinstance(block, str):
                texts.append(block)
        return "".join(texts)

    return str(content)


def get_career_advice(user_message: str) -> str:
    """
    Main entry point: takes a user's message, runs it through the
    career-advisor chain, and returns clean text.
    """
    response = career_chain.invoke({"user_message": user_message})
    return extract_text(response)