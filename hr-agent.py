"""
HR Agent That assistant that helps a recruter.
"""

import os
import json
from datetime import datetime
from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel
from typing import Literal, Optional, List
from collections import Counter

load_dotenv() # Load environment variables from .env file
client = OpenAI(api_key=os.getenv("GITHUB_TOKEN"), base_url="https://models.github.ai/inference") # Initialize OpenAI client

class IntentClassification(BaseModel):
    """
    A sample model for classifying user intents.
    The user intent can be one of the following:
    - Candidate Search,
    - Shortlist Candidates,
    - Email Draft,
    - Tiny Analytics.
    """
    intent: Literal["Candidate Search", "Shortlist Candidates", "Email Draft", "Tiny Analytics", "Unknown intent"]
    confidence: float
    reasoning: str

class ParseQuery(BaseModel):
    """
    A model for parsing candidate search queries.
    """
    role: Optional[str] = None
    skills: List[str] = []
    location: Optional[str] = None
    minExp: Optional[int] = None
    maxExp: Optional[int] = None
    availabilityWindowDays: Optional[int] = None
    limit: Optional[int] = None

def classify_intent(prompt: str) -> IntentClassification:
    """Classify user intent from the given prompt.
     Args:
        prompt (str): The user input prompt.
    Returns:
        IntentClassification: The classified intent with confidence and reasoning.
    """
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": """You are an intent classifier.
                    Classify the input into one of: Candidate Search, Shortlist Candidates, Email Draft, Tiny Analytics.
                    Always include a confidence between 0 and 1, and reasoning in plain English.
             if the input is ambiguous, choose unknown intent.
             Examples:
                    - "Save #1 #3 as 'FE-Intern-A'" → Shortlist Candidates
                    - "Save #2 #5 as 'Test'" → Shortlist Candidates
                    - "Show analytics" → Tiny Analytics
                    - "Find 5 React interns" → Candidate Search
                    - "Draft outreach email for FE-Intern-A" → Email Draft
                    """},
            {"role": "user", "content": prompt}
        ],
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "IntentClassification",
                "schema": IntentClassification.model_json_schema()
            }
        }
    )

    raw_content = response.choices[0].message.content

    data = json.loads(raw_content)

    return IntentClassification.model_validate(data)

def handle_intent(prompt: str, intent_obj: IntentClassification):
    """Handle the user intent by calling the appropriate function.
    Args:
    prompt (str): The user input prompt.
    intent_obj (IntentClassification): The classified intent object.
    Returns:
    The result of the intent handling function.
    """
    if intent_obj.intent == "Candidate Search":
        filters = parse_query(prompt)
        result = search_candidates(filters, load_candidates())
        count = 0
        for res in result:
            count += 1
            print(f"#{count} {res['firstName']} {res['lastName']}, {res['reason']} -> {res['score']}")

    elif intent_obj.intent == "Shortlist Candidates":
        parsed = parse_shortlist(prompt)
        result = save_shortlist(parsed["name"], parsed["candidate_ids"])

    elif intent_obj.intent == "Email Draft":
        parsed = parse_email_request(prompt)

        # Load shortlist
        with open("data/shortlists.json", "r") as f:
            content = f.read().strip()
            shortlists = json.loads(content) if content else {}
        candidate_ids = shortlists.get(parsed["shortlist_name"], [])

        # Load candidates
        candidates = load_candidates()
        recipients = [candidates[i-1] for i in candidate_ids if 0 < i <= len(candidates)]

        # Draft emails (list)
        emails = draft_email(recipients, parsed["job_title"], parsed["tone"])

        # Loop through each email → preview + edit
        final_emails = []
        for e in emails:
            e["html"] = html_template(e)

            while True:  # allow multiple edits
                print("\n--- Email Draft Preview ---")
                print("To:", e["to"])
                print("Subject:", e["subject"])
                print("HTML Preview:\n", e["html"])

                choice = input("Edit subject or closing? (y/n): ")
                if choice.lower() != "y":
                    break  # user is happy → go next candidate

                new_subject = input("Enter new subject (or press Enter to keep): ")
                if new_subject.strip():
                    e["subject"] = new_subject

                new_closing = input("Enter new closing line (or press Enter to keep): ")
                if new_closing.strip():
                    e["text"] += "\n\n" + new_closing

                # regenerate HTML after edits
                e["html"] = html_template(e)

            final_emails.append(e)

        return final_emails

    elif intent_obj.intent == "Tiny Analytics":
        result = analytics_summary()
        string = "Count by stage:"
        for stage, count in result["countByStage"].items():
            string += f"  {stage}: {count}"
        print(string)
        string = "Top skills:"
        for skill in result["topSkills"]:
            string += f"  {skill['skill']}: ({skill['count']})"
        print(string)

    else:
        result = {"error": "Unknown intent"}
        print("Sorry, I couldn't understand your request. Please try again with a different query.")
    return result

def parse_query(prompt: str) -> ParseQuery:
    """Parse the user free-text query into structured filters.
    In this function, we could use regex, but it's limited
    and doesn't scale well. Instead, we use an LLM with a
    well-defined schema to parse the query."""
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": """You are a parser for candidate search queries.
                Extract the following fields from the user request:
                - role (string, optional)
                - skills (list of strings)
                - location (string, optional)
                - minExp (int, optional)
                - maxExp (int, optional)
                - availabilityWindowDays (int, optional)
                - Always extract mentioned technologies (e.g., React, Python, Java) into skills, even if they look like the role/job title.

                Rules:
                - If experience range is mentioned like '0–2 years', extract minExp=0, maxExp=2.
                - If only '2 years' is mentioned, set minExp=maxExp=2.
                - If 'this month' is mentioned, availabilityWindowDays=30.
                - If 'next 45 days' is mentioned, availabilityWindowDays=45.
                - If 'immediately' is mentioned, availabilityWindowDays=0.
                - If user says "Find N ..." or "Give me N ...", extract limit=N

                Return valid JSON only.
                """},
            {"role": "user", "content": prompt}
        ],
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "ParseQuery",
                "schema": ParseQuery.model_json_schema()
            }
        }
    )

    raw_content = response.choices[0].message.content
    data = json.loads(raw_content)
    return ParseQuery.model_validate(data)

def parse_email_request(prompt: str) -> dict:
    """Parse email request details from the user prompt."""
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": """You are a parser for drafting emails to candidates.
                Extract the following fields from the user request:
             shortlist_name (string) → the name of the shortlist to use
             job_title (string) → the job title or role
             tone (string) → the tone of the email, e.g., formal, friendly"""},
            {"role": "user", "content": prompt}
        ],
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "ParseEmailRequest",
                "schema": {
                    "type": "object",
                    "properties": {
                        "shortlist_name": {"type": "string"},
                        "job_title": {"type": "string"},
                        "tone": {"type": "string"}
                    },
                    "required": ["shortlist_name", "job_title"]
                }
            }
        }
    )

    try:
        raw_content = response.choices[0].message.content
        data = json.loads(raw_content)
    except Exception as e:
        print("Error parsing Email request:", e)
        return {"shortlist_name": None, "job_title": None, "tone": None}
    
    data.setdefault("tone", "friendly")
    return data

def parse_shortlist(prompt: str) -> dict:
    """Parse the shortlist name and candidate IDs from the user prompt."""
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": """You are a parser for shortlisting candidates.
                Extract the following fields from the user request:
                - name (string) → the shortlist name
                - candidate_ids (list of integers) → the candidate numbers to save
                Return valid JSON only.
                """},
            {"role": "user", "content": prompt}
        ],
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "ParseShortlist",
                "schema": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "candidate_ids": {
                            "type": "array",
                            "items": {"type": "integer"}
                        }
                    },
                    "required": ["name", "candidate_ids"]
                }
            }
        }
    )

    try:
        raw_content = response.choices[0].message.content
        data = json.loads(raw_content)
    except Exception as e:
        print("Error parsing shortlist:", e)
        return {"name": None, "candidate_ids": []}

    return data

def search_candidates(filters: ParseQuery, candidates: List[dict]) -> List[dict]:
    """
    Strict filtering + scoring + limit:
      - Exclude candidates who don't match essential filters.
      - Score the remaining ones.
      - Return only top-N if limit is specified.
    """
    results = []
    today = datetime.today()

    for candidate in candidates:
        score = 0
        reasons = []

        # --- Strict filters ---
        # Skills: at least 1 must match if skills are requested
        if filters.skills:
            matched = [s for s in filters.skills if s.lower() in map(str.lower, candidate["skills"])]
            if not matched:
                continue
        else:
            matched = []

        # Location strict
        if filters.location and filters.location.lower() != candidate["location"].lower():
            continue

        # Experience strict
        exp = candidate.get("experienceYears", 0)
        if filters.minExp is not None and exp < filters.minExp:
            continue
        if filters.maxExp is not None and exp > filters.maxExp:
            continue

        # --- Scoring ---
        if matched:
            skill_points = 2 * len(matched)
            score += skill_points
            reasons.append(f"{'+'.join(matched)} (+{skill_points})")

        if filters.location and filters.location.lower() == candidate["location"].lower():
            score += 1
            reasons.append(f"{candidate['location']} (+1)")

        if filters.minExp is not None or filters.maxExp is not None:
            min_ok = filters.minExp is None or exp >= filters.minExp - 1
            max_ok = filters.maxExp is None or exp <= filters.maxExp + 1
            if min_ok and max_ok:
                score += 1
                reasons.append(f"{exp}y fits (+1)")

        if candidate.get("availabilityDate"):
            avail_date = datetime.strptime(candidate["availabilityDate"], "%Y-%m-%d")
            days_diff = (avail_date - today).days
            if filters.availabilityWindowDays is not None:
                if days_diff <= filters.availabilityWindowDays:
                    score += 1
                    reasons.append(f"available in {days_diff} days (+1)")
            else:
                if days_diff <= 45:
                    score += 1
                    reasons.append(f"available in {days_diff} days (+1)")

        # --- Build result ---
        candidate_copy = candidate.copy()
        candidate_copy["score"] = score
        candidate_copy["reason"] = ", ".join(reasons) if reasons else "Match"
        results.append(candidate_copy)

    # Sort by score (descending)
    results.sort(key=lambda x: x["score"], reverse=True)

    if filters.limit is not None:
        results = results[:filters.limit]

    return results

def load_candidates():
    """Load candidate data from a JSON file."""
    with open("data/candidates.json", "r") as f:
        candidates = json.load(f)
    return candidates

def save_shortlist(name: str, candidate_ids: list) -> dict:
    """Save shortlist by name with candidate IDs."""
    try:
        with open("data/shortlists.json", "r") as f:
            content = f.read().strip()
            shortlists = json.loads(content) if content else {}
    except (FileNotFoundError, json.JSONDecodeError):
        shortlists = {}

    shortlists[name] = candidate_ids

    with open("data/shortlists.json", "w") as f:
        json.dump(shortlists, f, indent=2)

    return {"ok": True, "shortlist": {name: candidate_ids}}

def draft_email(recipients: List[dict], job_title: str, tone: str = "friendly") -> List[dict]:
    """Generate personalized outreach emails (one per recipient)."""

    if not recipients:
        return []

    # load jobs once
    with open("data/jobs.json", "r", encoding="utf-8") as f:
        jobs = json.load(f)
    job = next((j for j in jobs if j["title"].lower() == job_title.lower()), None)
    jd_snippet = job["jdSnippet"] if job else ""

    emails = []
    for cand in recipients:
        first_name = cand.get("firstName", "there")
        prompt_user = f"""
Candidate: {first_name}
Job title: {job_title}
Job snippet: {jd_snippet}
Tone: {tone}
Write a short personalized outreach email to this candidate.
Return JSON with keys subject, text.
"""

        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": f"You are an assistant that writes recruiter outreach emails. Keep it short, clear, and {tone}."},
                {"role": "user", "content": prompt_user}
            ],
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "DraftEmail",
                    "schema": {
                        "type": "object",
                        "properties": {
                            "subject": {"type": "string"},
                            "text": {"type": "string"}
                        },
                        "required": ["subject", "text"]
                    }
                }
            }
        )

        raw = response.choices[0].message.content
        data = json.loads(raw)

        email = {
            "to": cand.get("email"),
            "subject": data.get("subject", "").strip(),
            "text": data.get("text", "").strip()
        }
        emails.append(email)

    return emails
def analytics_summary() -> dict:
    """Generate analytics summary: pipeline counts + top 3 skills with counts."""
    candidates = load_candidates()

    # --- Count by stage ---
    stage_counts = {}
    for c in candidates:
        stage = c.get("stage", "UNKNOWN")
        stage_counts[stage] = stage_counts.get(stage, 0) + 1

    # --- Count skills ---
    skill_counter = Counter()
    for c in candidates:
        for skill in c.get("skills", []):
            skill_counter[skill] += 1

    # top 3 with counts
    top_skills = [{ "skill": s, "count": n } for s, n in skill_counter.most_common(3)]

    return {
        "countByStage": stage_counts,
        "topSkills": top_skills
    }

def html_template(email: dict) -> str:
    """Convert email {subject, text} into a styled HTML version."""

    subject = email.get("subject", "Opportunity")
    text = email.get("text", "")

    paragraphs = "".join([f"<p>{line.strip()}</p>" for line in text.split("\n") if line.strip()])

    html = f"""
    <html>
      <head>
        <meta charset="UTF-8">
        <title>{subject}</title>
      </head>
      <body style="font-family: Arial, sans-serif; line-height: 1.6; color: #333; padding:20px;">
        <div style="max-width:600px; margin:auto; border:1px solid #ddd; border-radius:10px; padding:20px; background:#fafafa;">
          <h2 style="color:#2c3e50;">{subject}</h2>
          {paragraphs}
          <p style="margin-top:20px;"><strong>The Recruitment Team</strong></p>
        </div>
      </body>
    </html>
    """
    return html

if __name__ == "__main__":
    while True:
        prompt = input("> ")
        if prompt.lower() in ["exit", "quit"]:
            break
        intent = classify_intent(prompt)
        handle_intent(prompt, intent)