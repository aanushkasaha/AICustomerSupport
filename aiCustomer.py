# ai_customer_helper_personalized.py
import streamlit as st
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
import re
import json
import os

# --------- Configuration ----------
MODEL_NAME = "distilgpt2"  # lightweight transformer
MEMORY_FILE = "user_data.json"
# ----------------------------------

# Load tokenizer and model
st.info("Loading AI model, please wait...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
st.success("Model loaded successfully!")

# --------- Helper functions ----------
def get_ai_response(user_text, user_context="", max_tokens=100):
    """
    Generate AI response based on user input and optional saved context
    """
    full_prompt = f"{user_context}User: {user_text}\nAI:"
    input_ids = tokenizer.encode(full_prompt, return_tensors="pt")
    output_ids = model.generate(
        input_ids,
        max_new_tokens=max_tokens,
        temperature=0.7,
        top_p=0.9,
        pad_token_id=tokenizer.eos_token_id
    )
    response = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    response_text = response[len(full_prompt):].strip()
    return response_text or "I am here to help with your financial questions."

def extract_user_info(user_text):
    """
    Try to find basic user details from input text:
    - Name
    - Account type (savings, current, salary)
    - Loan type (home, car, personal, education)
    """
    info = {}
    # Look for user's name
    name_search = re.findall(r"my name is ([A-Za-z ]+)", user_text, re.IGNORECASE)
    if name_search:
        info['name'] = name_search[0].strip().title()

    # Look for account types
    account_search = re.findall(r"(savings|current|salary) account", user_text, re.IGNORECASE)
    if account_search:
        info['account_type'] = account_search[0].capitalize()

    # Look for loan types
    loan_search = re.findall(r"(home|car|personal|education) loan", user_text, re.IGNORECASE)
    if loan_search:
        info['loan_type'] = loan_search[0].capitalize()

    return info

def load_user_memory():
    """
    Load previously saved user info, if exists
    """
    if os.path.exists(MEMORY_FILE):
        with open(MEMORY_FILE, "r") as f:
            return json.load(f)
    return {}

def save_user_memory(memory_dict):
    """
    Save user info to a JSON file
    """
    with open(MEMORY_FILE, "w") as f:
        json.dump(memory_dict, f, indent=4)

# --------- Streamlit interface ----------
st.title("AI-powered Financial Assistant")
st.write("Ask me anything about your bank accounts, loans, or other finance-related questions.")
st.write("I can remember your details to make our conversation smoother!")

# Load saved memory
user_memory = load_user_memory()

# Personalized greeting
if 'name' in user_memory:
    st.success(f"Welcome back, {user_memory['name']}! 😊")
else:
    st.info("Hello! I don't know your name yet. You can tell me 'my name is ...' and I'll remember it!")

# User input
user_input = st.text_input("Type your question here:")

if user_input:
    # Extract any new details from user input
    new_info = extract_user_info(user_input)
    if new_info:
        user_memory.update(new_info)
        save_user_memory(user_memory)
        st.info(f"Saved your details: {new_info}")

    # Prepare context for AI
    context_text = "".join([f"{k}: {v}\n" for k, v in user_memory.items()])
    answer = get_ai_response(user_input, user_context=context_text)

    # Show AI response
    st.text_area("AI Response:", value=answer, height=150)
