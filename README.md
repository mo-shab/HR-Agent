# HR Agent – Recruiter Assistant

A simple command-line HR Agent that helps recruiters with intelligent candidate management using AI-powered natural language processing.

## Features

- **Search and rank candidates** - Find the best matches based on skills, location, experience, and availability
- **Save shortlists** - Organize candidates into named shortlists for easy management
- **Draft personalized outreach emails** - Generate customized recruitment emails automatically
- **Show tiny analytics** - Get insights into your candidate pipeline and top skills

## ⚙️ Setup

1. **Project Structure**
   Place the project files in a folder structure like this:
   ```
   hr-agent/
   ├── hr-agent.py
   ├── requirements.txt
   ├── .env
   └── data/
       ├── candidates.json
       ├── jobs.json
       └── shortlists.json (created automatically)
   ```

2. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```
   Make sure these packages are installed: `openai`, `pydantic`, `python-dotenv`

3. **Environment Configuration**
   Create a `.env` file in the project root:
   ```
   GITHUB_TOKEN=your_github_personal_access_token_here
   ```

4. **Data Files**
   Add your datasets under the `data/` directory:
   - `candidates.json` - Your candidate database
   - `jobs.json` - Available job positions
   - `shortlists.json` - Will be created automatically after first save

## ▶️ Run the Agent

From inside the project folder:
```bash
python hr-agent.py
```

The assistant will start a CLI loop where you can interact using natural language.
- Type your commands after the `>` prompt
- To exit, type: `exit`

## 💡 Example Usage

### 1. Search Candidates
```
> Find 5 React interns in Casablanca with 0–2 years, available this month
```
➡️ Returns top matching candidates with scores and reasons for ranking.

### 2. Save Shortlist
```
> Save #1 #3 as "FE-Intern-A"
```
➡️ Saves candidates #1 and #3 into a shortlist named "FE-Intern-A".

### 3. Draft Outreach Emails
```
> Draft an outreach email for "FE-Intern-A" using job "Frontend Intern" in friendly tone
```
➡️ Generates personalized emails for all candidates in the shortlist, previews subject + HTML content, and asks if you want to edit.

### 4. Analytics Dashboard
```
> Show analytics
```
➡️ Displays pipeline statistics and top skills across your candidate database.

## 🏗️ Architecture

The HR Agent uses:
- **Intent Classification** - AI-powered understanding of user requests
- **Natural Language Parsing** - Convert free-text queries into structured filters
- **Intelligent Scoring** - Rank candidates based on multiple criteria
- **GitHub AI Models** - Powered by GPT-4o-mini via GitHub's inference API

## 📋 Data Schema

### Candidates Structure
```json
{
  "firstName": "string",
  "lastName": "string",
  "email": "string",
  "location": "string",
  "experienceYears": number,
  "skills": ["string"],
  "availabilityDate": "YYYY-MM-DD",
  "stage": "SOURCED|APPLIED|INTERVIEWED|OFFER_SENT",
  "notes": "string"
}
```

### Jobs Structure
```json
{
  "title": "string",
  "location": "string",
  "skillsRequired": ["string"],
  "jdSnippet": "string"
}
```

## 🚀 Pro Tips

- Use natural language - the AI understands context and variations
- Be specific about requirements for better matching
- Combine multiple criteria: "Python developers in Rabat with 3+ years experience"
- Use availability windows: "available immediately", "within 30 days", "next month"
- Try different phrasings if results aren't what you expect

## 🔧 Troubleshooting

- **API Issues**: Verify your `GITHUB_TOKEN` in the `.env` file
- **File Not Found**: Ensure `data/` folder exists with required JSON files
- **JSON Errors**: Validate your JSON files are properly formatted
- **Dependencies**: Run `pip install -r requirements.txt` if modules are missing