#!/usr/bin/env python3
"""
expense_tracker_fixed.py

- Attempts to use Hugging Face zero-shot classifier (facebook/bart-large-mnli).
- If transformers or model loading fails, falls back to a lightweight keyword classifier.
- Ensures amounts are numeric and summary grouping works reliably.
"""

import json
from datetime import datetime
import pandas as pd

# Categories
CATEGORIES = ["Food", "Travel", "Shopping", "Education", "Bills", "Other"]

# Storage file
DATA_FILE = "expenses.json"

# Try to load transformers zero-shot pipeline; if it fails, we fall back to keyword classifier.
classifier = None
use_transformers = False
try:
    from transformers import pipeline
    try:
        # NOTE: this will download a model if not present and requires internet and torch installed.
        classifier = pipeline("zero-shot-classification", model="facebook/bart-large-mnli")
        use_transformers = True
        print("Using Hugging Face zero-shot classifier.")
    except Exception as e:
        # model download or runtime error
        print("Warning: couldn't initialize HF pipeline — falling back to keyword classifier.")
        print("Reason:", e)
        classifier = None
except Exception:
    print("Transformers not installed or import failed — using keyword classifier (offline).")
    classifier = None


def keyword_classify(text: str) -> str:
    t = (text or "").lower()
    if any(x in t for x in ["food", "pizza", "burger", "restaurant", "domino", "cafe", "meal", "breakfast", "lunch", "dinner"]):
        return "Food"
    if any(x in t for x in ["uber", "ola", "taxi", "bus", "train", "flight", "cab", "ride", "ticket", "travel", "metro"]):
        return "Travel"
    if any(x in t for x in ["buy", "bought", "notebook", "pen", "shirt", "shoe", "shopping", "amazon", "flipkart", "order"]):
        return "Shopping"
    if any(x in t for x in ["course", "book", "tuition", "university", "school", "education", "study", "exam"]):
        return "Education"
    if any(x in t for x in ["electricity", "internet", "bill", "bills", "rent", "water", "gas", "subscription", "netflix", "spotify"]):
        return "Bills"
    return "Other"


def load_expenses():
    try:
        with open(DATA_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            if isinstance(data, list):
                return data
            # if file contains something else, return empty list
            return []
    except FileNotFoundError:
        return []
    except json.JSONDecodeError:
        print("Warning: JSON decode error in", DATA_FILE, "- starting fresh.")
        return []


def save_expenses(expenses):
    with open(DATA_FILE, "w", encoding="utf-8") as f:
        json.dump(expenses, f, indent=4, ensure_ascii=False)


def classify_description(description: str) -> str:
    # Try HF pipeline if available (use named parameter candidate_labels)
    if classifier is not None:
        try:
            res = classifier(description, candidate_labels=CATEGORIES)
            if isinstance(res, dict) and "labels" in res and res["labels"]:
                top = res["labels"][0]
                if top in CATEGORIES:
                    return top
        except Exception as e:
            # fallback on any error
            print("Warning: HF classifier failed, falling back to keyword classifier. Reason:", e)
    return keyword_classify(description)


def add_expense(description: str, amount, forced_category: str = None):
    # validate amount and coerce to float
    try:
        amount_val = float(amount)
    except Exception:
        raise ValueError(f"Invalid amount: {amount!r}. Must be a number.")

    if forced_category:
        category = forced_category if forced_category in CATEGORIES else "Other"
    else:
        category = classify_description(description)

    expense = {
        "description": description,
        # store as float (rounded to 2 decimals)
        "amount": round(amount_val, 2),
        "category": category,
        "date": datetime.now().strftime("%Y-%m-%d")
    }

    expenses = load_expenses()
    expenses.append(expense)
    save_expenses(expenses)
    print(f"✅ Added: {description} - ₹{expense['amount']} [{category}]")


def show_summary():
    expenses = load_expenses()
    df = pd.DataFrame(expenses)
    if df.empty:
        print("No expenses recorded yet.")
        return

    # Ensure amount column exists and is numeric
    if "amount" not in df.columns:
        df["amount"] = 0.0
    df["amount"] = pd.to_numeric(df["amount"], errors="coerce").fillna(0.0)

    print("\n📊 Expense Summary (by category):")
    grouped = df.groupby("category", sort=False)["amount"].sum()
    # print nicely
    print(grouped.apply(lambda x: f"₹{x:.2f}").to_string())

    total = df["amount"].sum()
    print(f"\nTotal Spent: ₹{total:.2f}\n")


if __name__ == "__main__":
    # Example usage (same as your original)
    add_expense("Pizza from Domino's", 250)
    add_expense("Uber ride to office", 120)
    add_expense("Bought notebook", 50)
    show_summary()
