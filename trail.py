from database import *

init_db()

# Test mastery
mastery = get_mastery(1, "multiplication")

print("Initial mastery:", mastery)

# Save a question attempt
save_question_attempt(
    student_id=1,
    question="5 * 6",
    skill="multiplication",
    user_answer="25",
    correct=False
)

# Display wrong questions
wrong = get_wrong_questions(1)

print("Wrong questions:", wrong)