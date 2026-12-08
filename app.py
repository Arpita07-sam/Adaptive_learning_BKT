
import os
import json
import random
import sqlite3
import uuid

from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from flask import Flask, render_template, request, session
from google import genai
from google.genai import types

import adaptive_learning
import learning_plan as learning_plan_service
from bkt import get_thresholds, update_mastery
from bkt_api import bkt_bp
from learning_plan_api import learning_plan_bp
from database import (
    DB_PATH,
    get_all_mastery,
    get_mastery,
    init_db,
    save_mastery,
    save_quiz_history,
    load_quiz_history,
    get_latest_attempt
)

# --------------------------------------------------
# APPLICATION SETUP
# --------------------------------------------------

load_dotenv()

app = Flask(__name__)

app.secret_key = os.getenv(
    "FLASK_SECRET_KEY",
    "adaptlearn-development-secret"
)

# JSON API for BKT mastery, gaps, recommendations and history.
app.register_blueprint(bkt_bp)

# JSON API for personalized, versioned learning plans.
app.register_blueprint(learning_plan_bp)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not GEMINI_API_KEY:
    raise ValueError(
        "Gemini API key not found. Check your .env file."
    )

client = genai.Client(api_key=GEMINI_API_KEY)


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

SUBJECTS = [
    "Mathematics",
    "Science",
    "English",
    "Computer Science",
    "General Knowledge"
]

TOPICS = [
    "Mixed topics",
    "Arithmetic",
    "Algebra",
    "Geometry",
    "Physics",
    "Chemistry",
    "Biology",
    "Grammar",
    "Programming"
]

MATH_SUBJECTS = ["Mathematics"]

MATH_TOPICS = ["Number System"]

DIFFICULTIES = [
    "Beginner",
    "Intermediate",
    "Advanced"
]

active_quizzes = {}

# Initialize database
init_db()
quiz_history = load_quiz_history()


def get_current_student_id():
    """Return the current student ID from the session.

    The project does not include a login system, so it retains the existing
    single-student demo behaviour and defaults to student 1.
    """

    try:
        student_id = int(session.get("student_id", 1))
    except (TypeError, ValueError):
        student_id = 1

    return student_id if student_id > 0 else 1


def build_bkt_learning_plan(student_id):
    """Shape the active personalized plan for the dashboard template.

    The existing dashboard panel is reused unchanged: generated plans expose
    the same ``topic``/``score``/``priority``/``action`` keys and add optional
    estimated-time metadata for the template.
    """

    try:
        plan_items = learning_plan_service.build_dashboard_plan(student_id)
    except Exception:
        app.logger.exception(
            "Unable to build the personalized learning plan."
        )
        return []

    if plan_items:
        return plan_items

    # Fallback to the existing recommendation logic when there is no plan
    # yet (for example before the first quiz attempt).
    try:
        recommendations = adaptive_learning.build_recommendations(
            student_id,
            limit=10
        )
    except Exception:
        app.logger.exception(
            "Unable to build BKT learning recommendations."
        )
        return []

    return [
        {
            "topic": item["topic"],
            "subject": item.get("subject"),
            "score": item["score"],
            "action": item["action"],
            "priority": item["priority"],
            "mastery_status": item["mastery_status"],
            "recommended_difficulty": item[
                "recommended_difficulty"
            ],
            "estimated_minutes": None,
            "activity_count": 0,
            "plan_id": None,
        }
        for item in recommendations
    ]

# def generate_questions(subject, topic, difficulty, count):

#     prompt = f"""
# Create exactly {count} original multiple-choice questions.

# Subject: {subject}
# Topic: {topic}
# Difficulty: {difficulty}

# Rules:
# - Generate exactly four different options per question.
# - Only one option must be correct.
# - The answer must match one option exactly.
# - Include a topic and a short explanation.
# - Use clear language appropriate to the difficulty.
# - For Mixed topics, cover different topics in the subject.
# - Do not repeat questions within this quiz.

# Return JSON in this format:

# {{
#     "questions": [
#         {{
#             "topic": "Arithmetic",
#             "text": "What is 5 + 3?",
#             "options": ["6", "7", "8", "9"],
#             "answer": "8",
#             "explanation": "Five plus three equals eight."
#         }}
#     ]
# }}
# """

#     response = client.models.generate_content(
#         model="gemini-3.5-flash-lite",
#         contents=prompt,
#         config=types.GenerateContentConfig(
#             response_mime_type="application/json",
#             temperature=0.8
#         )
#     )

#     if not response.text:
#         raise ValueError("Gemini returned an empty response.")

#     data = json.loads(response.text)
#     questions = data.get("questions")

#     if not isinstance(questions, list) or len(questions) != count:
#         raise ValueError("Gemini returned an unexpected question list.")

#     for index, question in enumerate(questions):

#         if not isinstance(question, dict):
#             raise ValueError("Invalid question format.")

#         question_text = question.get("text")
#         question_topic = question.get("topic")
#         options = question.get("options")
#         answer = question.get("answer")
#         explanation = question.get("explanation")

#         if (
#             not isinstance(question_text, str)
#             or not question_text.strip()
#             or not isinstance(question_topic, str)
#             or not question_topic.strip()
#             or not isinstance(options, list)
#             or len(options) != 4
#             or not all(isinstance(option, str) for option in options)
#             or len(set(options)) != 4
#             or answer not in options
#             or not isinstance(explanation, str)
#         ):
#             raise ValueError("Gemini returned an invalid question.")

#         question["id"] = f"q{index + 1}"

#     return questions


import json
import time
import logging

from google.genai import errors, types


def generate_questions(subject, topic, difficulty, count):

    prompt = f"""
Create exactly {count} original multiple-choice questions.

Subject: {subject}
Topic: {topic}
Difficulty: {difficulty}

Rules:
- Generate exactly four different options per question.
- Only one option must be correct.
- The answer must match one option exactly.
- Include a topic and a short explanation.
- Use clear language appropriate to the difficulty.
- For Mixed topics, cover different topics in the subject.
- Do not repeat questions within this quiz.

Return JSON in this format:

{{
    "questions": [
        {{
            "topic": "Arithmetic",
            "text": "What is 5 + 3?",
            "options": ["6", "7", "8", "9"],
            "answer": "8",
            "explanation": "Five plus three equals eight."
        }}
    ]
}}
"""

    response = client.models.generate_content(
        model="gemini-2.5-flash-lite",
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.8
        )
    )

    for attempt in range(max_retries):

        try:

            response = client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.8
                )
            )

            if not response.text:
                raise ValueError(
                    "Gemini returned an empty response."
                )

            data = json.loads(response.text)

            questions = data.get("questions")

            if not isinstance(questions, list) or len(questions) != count:
                raise ValueError(
                    "Gemini returned an unexpected question list."
                )

            for index, question in enumerate(questions):

                if not isinstance(question, dict):
                    raise ValueError("Invalid question format.")

                question_text = question.get("text")
                question_topic = question.get("topic")
                options = question.get("options")
                answer = question.get("answer")
                explanation = question.get("explanation")

                if (
                    not isinstance(question_text, str)
                    or not question_text.strip()
                    or not isinstance(question_topic, str)
                    or not question_topic.strip()
                    or not isinstance(options, list)
                    or len(options) != 4
                    or not all(
                        isinstance(option, str) and option.strip()
                        for option in options
                    )
                    or len(set(options)) != 4
                    or not isinstance(answer, str)
                    or answer not in options
                    or not isinstance(explanation, str)
                    or not explanation.strip()
                ):
                    raise ValueError(
                        "Gemini returned an invalid question."
                    )

                question["id"] = f"q{index + 1}"

            logging.info(
                "Successfully generated %s quiz questions.",
                count
            )

            return questions

        except errors.ServerError as e:

            if attempt == max_retries - 1:
                logging.error(
                    "Gemini server unavailable after %s attempts: %s",
                    max_retries,
                    e
                )
                raise

            wait_time = 2 ** attempt

            logging.warning(
                "Gemini server error. Attempt %s/%s. "
                "Retrying in %s seconds.",
                attempt + 1,
                max_retries,
                wait_time
            )

            time.sleep(wait_time)

        except Exception as e:

            logging.exception(
                "Quiz generation or validation failed: %s",
                e
            )

            raise


# --------------------------------------------------
# EVALUATE STUDENT ANSWERS
# --------------------------------------------------

def evaluate_answers(questions, submitted_answers):

    topic_scores = {}
    review = []

    for question in questions:

        topic = question["topic"]
        selected = submitted_answers.get(question["id"])
        is_correct = selected == question["answer"]

        if topic not in topic_scores:
            topic_scores[topic] = {
                "correct": 0,
                "total": 0
            }

        topic_scores[topic]["total"] += 1

        if is_correct:
            topic_scores[topic]["correct"] += 1

        # time_taken = int(
        #     submitted_answers.get(f"time_{question['id']}", 0)
        # )

        # Get individual question time
        try:
            time_taken = max(
                0,
                int(submitted_answers.get(
                    f"time_{question['id']}", 0
                ))
            )
        except (ValueError, TypeError):
            time_taken = 0

        review.append({
            "text": question["text"],
            "selected": selected or "Not answered",
            "answer": question["answer"],
            "explanation": question["explanation"],
            "correct": is_correct,
            "time_taken": time_taken,
            "topic": topic,
            "question_id": question.get("id")
        })

        # review.append({
        #     "text": question["text"],
        #     "selected": selected,
        #     "answer": question["answer"],
        #     "explanation": question["explanation"],
        #     "correct": is_correct,
        #     "time_taken": time_taken
        # })

        # review.append({
        #     "text": question["text"],
        #     "selected": selected or "Not answered",
        #     "answer": question["answer"],
        #     "explanation": question["explanation"],
        #     "correct": is_correct
        # })

    results = []

    for topic, scores in topic_scores.items():

        percentage = round(
            scores["correct"] / scores["total"] * 100
        )

        if percentage < 40:
            status = "Needs improvement"
            recommendation = (
                "Revise the basics and practise easy questions."
            )

        elif percentage < 70:
            status = "Developing"
            recommendation = (
                "Review mistakes and practise more questions."
            )

        elif percentage < 100:
            status = "Almost mastered"
            recommendation = (
                "Practise more questions to confirm mastery."
            )

        else:
            status = "Strong performance"
            recommendation = (
                "Try more challenging questions."
            )

        results.append({
            "topic": topic,
            "score": percentage,
            "correct": scores["correct"],
            "total": scores["total"],
            "status": status,
            "recommendation": recommendation
        })

    return results, review




def get_wrong_questions(subject, topic):

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("""
        SELECT id, review
        FROM quiz_history
        WHERE subject = ? AND topic = ?
        ORDER BY id ASC
    """, (subject, topic))

    records = cursor.fetchall()
    conn.close()

    repeated_questions = []

    for quiz_id, review_data in records:

        review = json.loads(review_data)

        wrong_questions = [
            q for q in review
            if not q.get("correct", False)
        ]

        # Select maximum 2 wrong questions from each quiz
        selected = random.sample(
            wrong_questions,
            min(2, len(wrong_questions))
        )

        for question in selected:
            question["original_quiz_id"] = quiz_id
            question["is_repeated"] = True

            repeated_questions.append(question)

    return repeated_questions


# --------------------------------------------------
# AI LEARNING MODULE
# --------------------------------------------------

@app.route("/learn", methods=["GET", "POST"])
def learn():

    if request.method == "GET":
        return render_template(
            "learn.html",
            subjects=MATH_SUBJECTS,
            topics=MATH_TOPICS,
            lesson=None,
            error=None
        )

    subject = request.form.get("subject", "")
    topic = request.form.get("topic", "")

    if subject not in MATH_SUBJECTS or topic not in MATH_TOPICS:
        return render_template(
            "learn.html",
            subjects=MATH_SUBJECTS,
            topics=MATH_TOPICS,
            lesson=None,
            error="Please select a valid subject and topic."
        )
    
    prompt = f"""
You are an expert Mathematics teacher and textbook author.

Create a complete textbook-style chapter for:

Subject: {subject}
Topic: {topic}

The chapter must be detailed, accurate, beginner-friendly
and suitable for independent student learning.

Return valid JSON with exactly these fields:

{{
    "title": "Chapter title",
    "introduction": "Detailed introduction explaining the topic and its importance",
    "explanation": "Complete step-by-step theory with clear headings and subtopics",
    "key_points": [
        "Important definitions and concepts"
    ],
    "definitions": [
        "Definition with a clear explanation"
    ],
    "classifications": [
        "Types and categories with explanations and examples"
    ],
    "properties": [
        "Important properties and rules"
    ],
    "formulas": [
        {{
            "name": "Formula name",
            "formula": "Mathematical formula",
            "meaning": "Explain the formula"
        }}
    ],
    "examples": [
        "Simple examples explaining the concepts"
    ],
    "solved_examples": [
        {{
            "question": "Problem statement",
            "solution": "Step-by-step solution",
            "answer": "Final answer"
        }}
    ],
    "applications": [
        "Real-world applications with explanations"
    ],
    "important_questions": [
        {{
            "question": "Question",
            "answer": "Answer",
            "explanation": "Detailed explanation"
        }}
    ],
    "practice_questions": [
        {{
            "question": "Practice question",
            "answer": "Correct answer",
            "explanation": "Why this answer is correct"
        }}
    ],
    "recap": "Complete chapter summary"
}}

Teaching requirements:
- Cover the topic thoroughly like a standard textbook.
- Explain every important subtopic.
- Include relevant mathematical formulas.
- Include at least 5 solved examples.
- Include at least 5 real-world applications.
- Include at least 10 important questions with answers.
- Include at least 10 practice questions with answers.
- Arrange concepts from basic to advanced.
- Show calculations step by step.
- Never invent incorrect formulas or mathematical facts.
- Do not create unrelated content.
"""


    

#     prompt = f"""
# You are a friendly and patient AI teacher.

# Teach the student the following topic:

# Subject: {subject}
# Topic: {topic}

# Create a beginner-friendly lesson.

# Return valid JSON in exactly this structure:

# {{
#     "title": "Lesson title",
#     "introduction": "Simple introduction to the topic",
#     "explanation": "Detailed explanation with clear concepts",
#     "key_points": [
#         "Important point 1",
#         "Important point 2",
#         "Important point 3"
#     ],
#     "examples": [
#         "Example 1 with explanation",
#         "Example 2 with explanation"
#     ],
#     "recap": "Short summary of what the student learned"
# }}

# Teaching instructions:
# - Explain concepts step by step.
# - Use simple language.
# - Include practical examples wherever possible.
# - Include formulas where relevant.
# - Make the lesson useful for a beginner.
# - Do not create quiz questions in this lesson.
# """


    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.5
            )
        )

        if not response.text:
            raise ValueError("Empty lesson response from Gemini.")

        lesson = json.loads(response.text)

        required_fields = [
            "title",
            "introduction",
            "explanation",
            "key_points",
            "examples",
            "recap"
        ]

        for field in required_fields:
            if field not in lesson:
                raise ValueError(f"Missing lesson field: {field}")

        if (
            not isinstance(lesson["key_points"], list)
            or not isinstance(lesson["examples"], list)
        ):
            raise ValueError("Invalid lesson format.")

        return render_template(
            "learn.html",
            subjects=MATH_SUBJECTS,
            topics=MATH_TOPICS,
            lesson=lesson,
            subject=subject,
            topic=topic,
            error=None
        )

    except Exception:
        app.logger.exception("AI lesson generation failed.")

        return render_template(
            "learn.html",
             subjects=MATH_SUBJECTS,
             topics=MATH_TOPICS,
             lesson=None,
             subject=subject,
             topic=topic,
             error="Unable to generate the lesson. Please try again."
        )



# --------------------------------------------------
# STUDENT DASHBOARD
# --------------------------------------------------

@app.route("/dashboard")
def dashboard():

    student_id = get_current_student_id()

    mastery_data = get_all_mastery(student_id)


    quiz_history = load_quiz_history(student_id=student_id)

    if not quiz_history:

        return render_template(
            "dashboard.html",
            mastery_data=mastery_data,
            has_real_data=False,
            overall_score=0,
            correct_answers=0,
            total_questions=0,
            strong_count=0,
            weak_count=0,
            topics=[],
            strengths=[],
            weak_topics=[],
            latest_results=[],
            learning_plan=build_bkt_learning_plan(student_id),
            score_improvement=0
        )

    topic_data = {}

    quiz_scores = []

    # Combine topic results from all completed quizzes

    for attempt in quiz_history:

        for result in attempt.get("results", []):

            topic = result["topic"]

            if topic not in topic_data:
                topic_data[topic] = {
                    "correct": 0,
                    "total": 0
                }

            topic_data[topic]["correct"] += result["correct"]
            topic_data[topic]["total"] += result["total"]

        attempt_total = sum(
            item["total"] for item in attempt.get("results", [])
        )

        attempt_correct = sum(
            item["correct"] for item in attempt.get("results", [])
        )

        attempt_score = round(
            attempt_correct / attempt_total * 100
        ) if attempt_total else 0

        quiz_scores.append(attempt_score)

    # Calculate topic-wise performance

    topics = []

    for topic, data in topic_data.items():

        score = round(
            data["correct"] / data["total"] * 100
        ) if data["total"] else 0

        if score < 40:
            status = "Needs improvement"

        elif score < 70:
            status = "Developing"

        elif score < 100:
            status = "Almost mastered"

        else:
            status = "Strong performance"

        topics.append({
            "topic": topic,
            "score": score,
            "correct": data["correct"],
            "total": data["total"],
            "status": status
        })

    topics.sort(key=lambda item: item["score"])

    # Overall performance

    correct_answers = sum(
        item["correct"] for item in topics
    )

    total_questions = sum(
        item["total"] for item in topics
    )

    overall_score = round(
        correct_answers / total_questions * 100
    ) if total_questions else 0

    # Strengths and knowledge gaps

    strengths = [
        item["topic"]
        for item in topics
        if item["score"] >= 70
    ]

    weak_topics = [
        item["topic"]
        for item in topics
        if item["score"] < 70
    ]

    # Improvement between first and latest quiz

    first_score = quiz_scores[0] if quiz_scores else 0
    latest_score = quiz_scores[-1] if quiz_scores else 0

    score_improvement = latest_score - first_score

    # Personalized learning plan

    learning_plan = []

    for item in topics:

        if item["score"] < 40:

            action = (
                "Revise basic concepts and solve easy examples."
            )
            priority = "High"

        elif item["score"] < 70:

            action = (
                "Review mistakes and practise intermediate questions."
            )
            priority = "Medium"

        else:

            action = (
                "Try advanced questions to strengthen mastery."
            )
            priority = "Low"

        learning_plan.append({
            "topic": item["topic"],
            "score": item["score"],
            "action": action,
            "priority": priority
        })

    # Highest-priority topics first

    learning_plan.sort(
        key=lambda item: item["score"]
    )

    # Once BKT has mastery data, its recommendations take precedence over
    # the simple quiz-score plan. The dashboard template is unchanged.
    bkt_learning_plan = build_bkt_learning_plan(student_id)

    if bkt_learning_plan:
        learning_plan = bkt_learning_plan

    # Lightweight plan metadata for the existing panel. The template only
    # renders it when a generated plan exists, so the default look is
    # unchanged for new learners.
    learning_plan_meta = None
    try:
        active_plan = learning_plan_service.get_active_plan(student_id)
        if active_plan and active_plan.get("topics"):
            learning_plan_meta = {
                "id": active_plan["id"],
                "title": active_plan.get("title"),
                "version": active_plan.get("version"),
                "summary": active_plan.get("summary"),
                "start_date": active_plan.get("start_date"),
                "end_date": active_plan.get("end_date"),
                "duration_days": active_plan.get("duration_days"),
                "estimated_minutes": active_plan.get(
                    "estimated_minutes"
                ),
                "completion_percent": active_plan.get(
                    "completion_percent"
                ),
            }
    except Exception:
        app.logger.exception(
            "Unable to load personalized plan metadata."
        )

    return render_template(
        "dashboard.html",
        has_real_data=True,
        overall_score=overall_score,
        correct_answers=correct_answers,
        total_questions=total_questions,
        strong_count=len(strengths),
        weak_count=len(weak_topics),
        topics=topics,
        strengths=strengths,
        weak_topics=weak_topics,
        latest_results=quiz_history[-5:],
        learning_plan=learning_plan,
        learning_plan_meta=learning_plan_meta,
        score_improvement=score_improvement
    )


# --------------------------------------------------
# QUIZ PAGE
# --------------------------------------------------

@app.route("/", methods=["GET", "POST"])
def quiz():

    if request.method == "GET":

        old_id = session.pop("quiz_id", None)

        if old_id:
            active_quizzes.pop(old_id, None)

        session.pop("quiz_subject", None)
        session.pop("quiz_topic", None)
        session.pop("quiz_difficulty", None)

        return render_template(
            "quiz.html",
            questions=None,
            subjects=SUBJECTS,
            topics=TOPICS,
            difficulties=DIFFICULTIES
        )

    action = request.form.get("action")

    # START QUIZ

    
    if action == "start":

        subject = request.form.get("subject", "")
        topic = request.form.get("topic", "")
        difficulty = request.form.get("difficulty", "")

        try:
            count = int(request.form.get("count", "5"))
        except ValueError:
            return "Please choose 5 or 10 questions.", 400

        if (
            subject not in SUBJECTS
            or not topic.strip()
            or difficulty not in DIFFICULTIES
            or count not in [5, 10]
        ):
            return "Please select valid quiz options.", 400

        # ------------------------------------------
        # ADAPTIVE DIFFICULTY
        # ------------------------------------------

        difficulty_order = [
            "Beginner",
            "Intermediate",
            "Advanced"
        ]

        student_id = get_current_student_id()

        previous_attempt = get_latest_attempt(
            subject,
            topic,
            student_id=student_id
        )

        # previous_attempt = None

        # # Find the latest matching quiz attempt
        # for attempt in reversed(quiz_history):

        #     if (
        #         attempt.get("subject") == subject
        #         and attempt.get("topic") == topic
        #     ):
        #         previous_attempt = attempt
        #         break

        if previous_attempt:

            previous_results = previous_attempt.get("results", [])

            total_correct = sum(
                item["correct"] for item in previous_results
            )

            total_questions = sum(
                item["total"] for item in previous_results
            )

            previous_score = (
                total_correct / total_questions * 100
                if total_questions else 0
            )

            current_index = difficulty_order.index(difficulty)

            if previous_score >= 80:
                current_index = min(
                    current_index + 1,
                    len(difficulty_order) - 1
                )

            elif previous_score < 50:
                current_index = max(current_index - 1, 0)

            difficulty = difficulty_order[current_index]

        # If BKT already knows this topic, use the stored mastery instead of
        # relying only on the previous raw quiz percentage.
        try:
            mastery_state = adaptive_learning.get_topic_mastery(
                student_id,
                topic,
                subject
            )

            if mastery_state.get("attempts", 0) > 0:
                difficulty = recommend_difficulty(
                    mastery_state["mastery_probability"]
                )

        except Exception:
            app.logger.exception(
                "Unable to apply BKT difficulty recommendation."
            )

        # ------------------------------------------
        # GENERATE ADAPTIVE QUIZ
        # ------------------------------------------

        try:

            questions = generate_questions(
                subject,
                topic,
                difficulty,
                count
            )

            quiz_id = str(uuid.uuid4())

            active_quizzes[quiz_id] = questions

            session["quiz_id"] = quiz_id
            session["quiz_subject"] = subject
            session["quiz_topic"] = topic
            session["quiz_difficulty"] = difficulty

            return render_template(
                "quiz.html",
                questions=questions,
                subjects=SUBJECTS,
                topics=TOPICS,
                difficulties=DIFFICULTIES,
                subject=subject,
                topic=topic,
                difficulty=difficulty
            )

        except Exception as e:
            print("GEMINI ERROR:", repr(e), flush=True)

            app.logger.exception(
                "Gemini quiz generation failed."
            )

            return (
                "Quiz generation failed. Check the VS Code terminal. "
                "Verify your Gemini API key, quota, model access "
                "and internet connection.",
                500
            )


    # SUBMIT QUIZ

    if action == "submit":

        quiz_id = session.get("quiz_id")

        questions = active_quizzes.get(quiz_id)

        if not questions:
            return (
                "Your quiz expired. Please generate a new one.",
                400
            )

        results, review = evaluate_answers(
            questions,
            request.form
        )

        # Get total quiz time
        try:
            total_time = max(
                0,
                int(request.form.get("total_time", 0))
            )
        except (ValueError, TypeError):
            total_time = 0

        # Save completed quiz

        # quiz_history.append({
        #     "subject": session.get("quiz_subject", "Unknown"),
        #     "topic": session.get("quiz_topic", "Unknown"),
        #     "difficulty": session.get(
        #         "quiz_difficulty", "Beginner"
        #     ),
        #     "date": datetime.now().strftime("%d %b %Y, %I:%M %p"),
        #     "results": results,
        #     "review": review
        # })

        # # Save history permanently

        # save_quiz_history()

        # Save completed quiz in SQLite

        # Create completed quiz attempt
        student_id = get_current_student_id()

        attempt = {
            "student_id": student_id,
            "quiz_uid": quiz_id,
            "subject": session.get("quiz_subject", "Unknown"),
            "topic": session.get("quiz_topic", "Unknown"),
            "difficulty": session.get(
                "quiz_difficulty", "Beginner"
            ),
            "date": datetime.now().strftime("%d %b %Y, %I:%M %p"),
            "total_time": total_time,
            "results": results,
            "review": review
        }

        # Save to SQLite
        attempt_id = save_quiz_history(attempt)

        # Update the BKT mastery state for every answered question and
        # persist the per-question attempt history.
        try:
            adaptive_learning.process_quiz_submission(
                student_id=student_id,
                subject=attempt["subject"],
                review_items=review,
                quiz_attempt_id=attempt_id,
                source="quiz"
            )

        except Exception:
            app.logger.exception(
                "Failed to update BKT mastery after quiz submission."
            )

        # Adapt any active personalized plan after new mastery evidence.
        try:
            learning_plan_service.on_quiz_submitted(
                student_id=student_id,
                subject=attempt["subject"],
                quiz_attempt_id=attempt_id,
            )
        except Exception:
            app.logger.exception(
                "Failed to adapt the personalized learning plan."
            )

        # Update current application history
        quiz_history.append(attempt)

        # attempt = {
        #     "subject": session.get("quiz_subject", "Unknown"),
        #     "topic": session.get("quiz_topic", "Unknown"),
        #     "difficulty": session.get(
        #         "quiz_difficulty", "Beginner"
        #     ),
        #     "date": datetime.now().strftime("%d %b %Y, %I:%M %p"),
        #     "total_time": total_time,
        #     "results": results,
        #     "review": review
        # }

        # save_quiz_history(attempt)

        # Clear active quiz

        active_quizzes.pop(quiz_id, None)

        session.pop("quiz_id", None)
        session.pop("quiz_subject", None)
        session.pop("quiz_topic", None)
        session.pop("quiz_difficulty", None)

        return render_template(
            "result.html",
            results=results,
            review=review,
            total_time=total_time
        )

    return "Invalid request.", 400


def process_answer(student_id, skill, is_correct):

    current = get_mastery(student_id, skill)

    updated = update_mastery(
        current,
        is_correct
    )

    save_mastery(
        student_id,
        skill,
        updated
    )

    return updated


def recommend_difficulty(mastery):

    thresholds = get_thresholds()

    if mastery < thresholds["developing"]:
        return "Beginner"

    elif mastery < thresholds["mastered"]:
        return "Intermediate"

    else:
        return "Advanced"



# --------------------------------------------------
# RUN APPLICATION
# --------------------------------------------------

if __name__ == "__main__":
    app.run(debug=True)
