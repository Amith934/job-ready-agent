import os
import requests
from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI

# Load environment variables from .env (GOOGLE_API_KEY)
load_dotenv()

# Small, fast model reused specifically for tool-internal reasoning
_tool_llm = ChatGoogleGenerativeAI(
    model="gemini-flash-lite-latest",
    google_api_key=os.getenv("GOOGLE_API_KEY"),
    temperature=0.3
)


def _extract_text(response) -> str:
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


@tool
def evaluate_github_profile(username: str) -> str:
    """
    Fetch and summarize a GitHub user's public profile: repo count,
    most-used languages, and recent activity. Use this when the student
    provides a GitHub username to evaluate.
    """
    try:
        user_resp = requests.get(f"https://api.github.com/users/{username}", timeout=10)
        if user_resp.status_code == 404:
            return f"No GitHub user found with username '{username}'."
        user_resp.raise_for_status()
        user_data = user_resp.json()

        repos_resp = requests.get(
            f"https://api.github.com/users/{username}/repos",
            params={"sort": "updated", "per_page": 10},
            timeout=10
        )
        repos_resp.raise_for_status()
        repos_data = repos_resp.json()

        languages = {}
        for repo in repos_data:
            lang = repo.get("language")
            if lang:
                languages[lang] = languages.get(lang, 0) + 1

        top_languages = sorted(languages.items(), key=lambda x: -x[1])[:5]
        recent_repo_names = [r["name"] for r in repos_data[:5]]

        summary = (
            f"GitHub user: {username}\n"
            f"Public repos: {user_data.get('public_repos', 0)}\n"
            f"Followers: {user_data.get('followers', 0)}\n"
            f"Top languages (from recent repos): {', '.join(f'{l} ({c})' for l, c in top_languages) or 'None detected'}\n"
            f"5 most recently updated repos: {', '.join(recent_repo_names) or 'None'}\n"
            f"Bio: {user_data.get('bio') or 'Not set'}"
        )
        return summary

    except requests.exceptions.RequestException as e:
        return f"Could not reach GitHub API: {e}"


@tool
def search_job_requirements(role: str) -> str:
    """
    Summarize the typical skills, tools, and qualifications required for a given
    job role (e.g. 'backend developer', 'data analyst'). Based on general knowledge
    of current industry expectations, not a live job board scrape. Use this when
    the student names a target role.
    """
    prompt = (
        f"List the typical technical skills, tools, and qualifications employers "
        f"look for in an entry-level '{role}' position in 2026. "
        f"Be specific and concise, structured as a short bullet list."
    )
    response = _tool_llm.invoke(prompt)
    return _extract_text(response)


@tool
def analyze_skill_gap(current_skills: str, target_role: str) -> str:
    """
    Compare a student's current skills against what's typically required for a
    target role, and return a clear gap analysis. Use this after learning both
    the student's current skills and their target role.
    """
    prompt = (
        f"A student targeting the role '{target_role}' currently knows: {current_skills}.\n"
        f"Identify: (1) skills they already have that are relevant, "
        f"(2) important skills they are missing, (3) priority order to learn the missing ones. "
        f"Be concise and specific."
    )
    response = _tool_llm.invoke(prompt)
    return _extract_text(response)