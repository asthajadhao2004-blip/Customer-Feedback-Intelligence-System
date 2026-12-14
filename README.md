*Customer Feedback Intelligence System*

From "What did customers complain about?" to "What should management fix first?"

An end-to-end customer-review analysis project built in Python (Pandas, Matplotlib) with a Generative AI response layer. It turns raw e-commerce reviews into a ranked, owner-assigned, action-attached worklist for management, and drafts a personalized reply to each priority customer. No machine learning model is required: the logic is rule-based, transparent and auditable.

Built as part of the Imarticus Data Science Internship Assessment: Python Foundations & Gen AI.

Problem Statement

Online retailers receive thousands of reviews every month. Roughly half of them can be critical, and reading them one by one is not scalable. A simple "negative review to keyword to email" pipeline tells you what customers said, but not:

which complaint to handle first,
why it happened,
who should own it,
what action to take, and
how to respond to the customer.

This project answers all five questions.

Key Idea (USP)

The project does not just analyse what customers complained about. It determines which complaint should be handled first, why it happened, what action should be taken, and automatically generates a personalized customer response.

Original pipeline: Review → Negative Review → Keywords → Email

Upgraded pipeline: Review → Sentiment/Severity → Root Cause → Priority Score → Business Impact → Recommended Action → Context-Aware GenAI Response → Management Dashboard

Dataset

Built against the standard Kaggle Women's Clothing E-Commerce Reviews schema:

Clothing ID, Age, Title, Review Text, Rating, Recommended IND, Positive Feedback Count, Division Name, Department Name, Class Name

A small illustrative sample, sample_reviews.csv (23 reviews), is used so the notebook runs end to end out of the box. Keep it in the same folder as the notebook.
To run at scale, change DATA_PATH in the first code cell to the full Kaggle CSV (22K+ reviews).
Project Workflow
#	Stage	Question it answers
1	Data Wrangling	Is the data clean and usable?
2	Rule-Based Filtering & Keyword Insights	What are customers unhappy about overall?
3	Root Cause Detection	Why did each complaint happen?
4	Complaint Priority Score	Which complaints are most urgent?
5	Business Impact Score	Which complaints are most visible and damaging to the brand?
6	Smart Action Recommendation	What should we do about each one?
7	Context-Aware GenAI Response	How do we close the loop with the customer?
8	Management Dashboard	What should management fix first, and why?

Every analytical step is followed by a written inference that explains what the numbers mean for the business, so the notebook reads as a self-contained business case.

1. Data Wrangling
Handles missing values in Title, Review Text and Positive Feedback Count, and drops rows with no Rating.
Cleans text (lowercase, strip special characters, collapse whitespace) into a Clean Review column.
Computes review_len for every review up front.
Plots the rating distribution and reports the average rating and recommendation rate.
2. Rule-Based Filtering & Keyword Insights
Filters critical reviews (rating of 2 stars or below).
Counts the most frequent complaint keywords using collections.Counter and a stopword list.
3. Root Cause Detection

Maps complaint keywords to four categories that correspond to real teams:

Root cause	Example keywords
Product Quality	broken, zipper, seams, cheap, damaged
Logistics	late, arrived, delivery, shipping
Customer Service	rude, unhelpful, ignored, dismissive
Refund Process	refund, return, reimburse

Each review gets a root-cause label and a Root Cause Hits confidence count. Reviews that match nothing are tagged Unclassified.

4. Complaint Priority Score (0–100)
Signal	Weight
Rating severity	40%
Review length (detail / actionability)	25%
Root-cause keyword hits (confidence)	20%
Positive Feedback Count (visibility)	15%

Scores are classified as Critical (70 and above), High (50 and above), Medium (30 and above) or Low. All weights and thresholds are explicit constants and can be tuned.

5. Business Impact Score

Impact = severity × (1 + Positive Feedback Count)

This separates how bad a complaint is from how visible it already is, so management can tell "fix the process" work from "contain the PR damage" work. A visibility-vs-priority scatter plot highlights high-impact complaints.

6. Smart Action Recommendation

A transparent decision table maps (Root Cause, Priority Level) to a proportional remedy, for example:

Product Quality + Critical → Full Refund + QA Escalation
Logistics + High → Logistics Escalation + Discount
Customer Service + Critical → Escalate to Support Manager + Refund
Low priority → Standard Apology
7. Context-Aware GenAI Response
Selects the top 3 critical reviews by Priority Score.
LLM path: calls the OpenAI Chat Completions API (gpt-4o-mini) with the review, root cause, priority and approved remedy. The prompt tells the model not to invent a different remedy. Includes retries, error handling and hidden API-key entry.
Offline fallback: a rule-based template that produces the same facts without an API key.

Design principle: business logic decides the facts, and the language model only decides the wording.

8. Management Dashboard
KPI summary: total reviews, % critical, top root cause, Critical/High counts, most-impacted department and the #1 business-impact review.
Three-panel chart: root-cause share, priority spread and recommended actions.
Top-5 "what to fix first" worklist, ranked by Priority Score with owner and action.
Key Findings (on the sample data)
23 reviews analyzed; 11 (47.8%) are critical (1–2 stars).
Ratings are bimodal: customers are either delighted or frustrated, with few neutral reviews.
Complaint keywords cluster into product quality, logistics and customer service/refund themes.
Ranking by the composite Priority Score gives a more useful order than sorting by star rating alone.
Tech Stack
Python 3
Pandas, NumPy: data wrangling
Matplotlib: visualizations
re, collections: text cleaning and keyword counting
OpenAI API (optional): personalized email generation
Getting Started
Clone the repository
bash
git clone <your-repo-url>
cd <your-repo-folder>
Install dependencies
bash
pip install pandas numpy matplotlib openai jupyter
Add the data: place sample_reviews.csv next to the notebook, or point DATA_PATH to the full Kaggle CSV.
(Optional) Set your OpenAI key for the LLM email step:
bash
export OPENAI_API_KEY="your-key-here"      # macOS / Linux
setx OPENAI_API_KEY "your-key-here"        # Windows

If no key is set, the notebook asks for one securely, or you can use the offline fallback template.

Run the notebook
bash
jupyter notebook Customer_Feedback_Intelligence_System_fixed.ipynb
Repository Structure
├── Customer_Feedback_Intelligence_System_fixed.ipynb   # Main analysis notebook
├── sample_reviews.csv                                  # Sample dataset (23 reviews)
└── README.md
Limitations
The sample has only 23 reviews, so the results illustrate the method and are not statistically meaningful.
Root-cause detection uses keyword matching, so it can miss complaints phrased in unfamiliar ways. The Unclassified bucket helps show where to expand the keyword bank.
Priority weights and thresholds are judgment-based and should be recalibrated on the full dataset against real operational capacity.
Future Improvements
Re-run on the full Kaggle dataset and tune the Priority Score cut-offs (70/50/30).
Add a Department × Root Cause cross-tab to target supplier audits.
Track Business Impact Score over time to catch complaints that are gaining visibility.
Move ACTION_RULES into a config file so operations teams can tune remedies without editing code.
Add an ML-based sentiment or topic model alongside the rules and compare results.
Author

Aastha Jadhao Data Science Apprentice, Imarticus Learning LinkedIn
