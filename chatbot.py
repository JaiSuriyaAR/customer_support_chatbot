import os
import re
import pandas as pd
import spacy
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

# 1. Path & Dataset Setup
DATA_PATH = r"E:\customer_support_chatbot\customer_support_chatbot_updated.csv"

additional_data = [
    {"Question": "Can I talk to a human agent?", "Intent": "Human Handoff"},
    {"Question": "My package hasn’t arrived yet.", "Intent": "Order Tracking"},
    {"Question": "I want to cancel my order.", "Intent": "Refund Request"},
    {"Question": "The website isn’t loading.", "Intent": "Tech Support"},
    {"Question": "Are you open on weekends?", "Intent": "General Info"},
    {"Question": "How do I reset my password?", "Intent": "Tech Support"},
    {"Question": "Do you offer international shipping?", "Intent": "General Info"},
    {"Question": "What's your return policy?", "Intent": "General Info"},
    {"Question": "Hello, anyone there?", "Intent": "Greeting"},
    {"Question": "Hey, can you help me with my order?", "Intent": "Order Tracking"},
    {"Question": "Let me speak to a real person.", "Intent": "Human Handoff"},
    {"Question": "Where is order ORD-12345?", "Intent": "Order Tracking"},
    {"Question": "Can I get a refund for #123?", "Intent": "Refund Request"},
    {"Question": "The payment page isn’t working.", "Intent": "Tech Support"},
    {"Question": "Are your services available 24/7?", "Intent": "General Info"},
    {"Question": "Hi!", "Intent": "Greeting"},
    {"Question": "Can I track my shipment?", "Intent": "Order Tracking"},
    {"Question": "Help me cancel my purchase.", "Intent": "Refund Request"},
    {"Question": "Something's wrong with the app.", "Intent": "Tech Support"},
    {"Question": "What are your customer care hours?", "Intent": "General Info"},
    {"Question": "I want to speak with support.", "Intent": "Human Handoff"},
    {"Question": "Track my delivery, please.", "Intent": "Order Tracking"},
    {"Question": "How do I return a damaged item?", "Intent": "Refund Request"},
    {"Question": "I keep getting logged out.", "Intent": "Tech Support"},
    {"Question": "Where can I find your office?", "Intent": "General Info"},
    {"Question": "Good evening!", "Intent": "Greeting"},
    {"Question": "Can you check my package status?", "Intent": "Order Tracking"},
    {"Question": "I'd like to initiate a return.", "Intent": "Refund Request"},
    {"Question": "App is crashing on startup.", "Intent": "Tech Support"},
    {"Question": "When does your sale end?", "Intent": "General Info"},
    {"Question": "Please connect me to an agent.", "Intent": "Human Handoff"},
    {"Question": "Is my item out for delivery?", "Intent": "Order Tracking"},
    {"Question": "How long do refunds take?", "Intent": "Refund Request"},
    {"Question": "Can't update my profile info.", "Intent": "Tech Support"},
    {"Question": "Do you have a FAQ page?", "Intent": "General Info"},
    {"Question": "Hey!", "Intent": "Greeting"},
    {"Question": "What’s the status of my order?", "Intent": "Order Tracking"},
    {"Question": "I'd like a refund.", "Intent": "Refund Request"},
    {"Question": "App won’t open.", "Intent": "Tech Support"},
    {"Question": "Can I change my delivery address?", "Intent": "General Info"},
    {"Question": "I need to talk to someone.", "Intent": "Human Handoff"},
    {"Question": "Give me a delivery update.", "Intent": "Order Tracking"},
    {"Question": "Return item #55432.", "Intent": "Refund Request"},
    {"Question": "App is slow to respond.", "Intent": "Tech Support"},
    {"Question": "What’s your phone number?", "Intent": "General Info"},
    {"Question": "Hi there!", "Intent": "Greeting"},
    {"Question": "What does 'order in progress' mean?", "Intent": "Order Tracking"},
    {"Question": "How to cancel an order?", "Intent": "Refund Request"},
    {"Question": "Can't access my account.", "Intent": "Tech Support"},
    {"Question": "Where can I learn more about your services?", "Intent": "General Info"},
]

# Load existing dataset or create a new base DataFrame
if os.path.exists(DATA_PATH):
    df = pd.read_csv(DATA_PATH)
    df.columns = df.columns.str.strip()
else:
    df = pd.DataFrame(columns=["Question", "Intent"])

# Merge data and drop duplicate rows to prevent endless duplication on every run
additional_df = pd.DataFrame(additional_data)
df = pd.concat([df, additional_df], ignore_index=True)
df.drop_duplicates(subset=["Question"], inplace=True)
df.dropna(subset=["Question", "Intent"], inplace=True)

# Save back cleaned data
df.to_csv(DATA_PATH, index=False)

queries = df["Question"]
labels = df["Intent"]

# 2. Load SpaCy Model
try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    print("SpaCy model not found. Run: python -m spacy download en_core_web_sm")
    exit()

# Optional Lemmatizer to improve Vectorizer quality
def preprocess_text(text):
    doc = nlp(text.lower())
    return " ".join([token.lemma_ for token in doc if not token.is_punct])

# 3. Model Pipeline
model = Pipeline([
    ("vectorizer", CountVectorizer(preprocessor=preprocess_text, ngram_range=(1, 2))),
    ("classifier", LogisticRegression(max_iter=1000))
])
model.fit(queries, labels)

# 4. Response Mapping
responses = {
    "Greeting": "Hello! How can I assist you today?",
    "Order Tracking": "You can track your order by visiting our tracking page.",
    "Refund Request": "I can assist with refunds. Please provide your order number.",
    "Tech Support": "Can you describe the issue you're facing?",
    "General Info": "You can check our website for business hours and policies.",
    "Human Handoff": "Connecting you to a support agent now...",
    "Unknown": "Sorry, I didn’t understand that. Could you rephrase?"
}

# 5. Entity Extraction
def extract_entities(text):
    doc = nlp(text)
    return {ent.label_: ent.text for ent in doc.ents}

def custom_entity_recognition(text):
    entities = {}
    order_match = re.search(r"(#\d+|ORD-\d+|\b\d{5}\b)", text, re.IGNORECASE)
    if order_match:
        entities["ORDER_NUMBER"] = order_match.group()
    account_match = re.search(r"user\d+", text, re.IGNORECASE)
    if account_match:
        entities["ACCOUNT_ID"] = account_match.group()
    return entities

# 6. Core Response Logic
def chatbot_response(user_input):
    # Predict probabilities to filter low-confidence predictions
    probs = model.predict_proba([user_input])[0]
    max_prob = max(probs)
    
    if max_prob < 0.25:  # Confidence threshold fallback
        intent = "Unknown"
    else:
        intent = model.classes_[probs.argmax()]

    standard_entities = extract_entities(user_input)
    custom_entities = custom_entity_recognition(user_input)
    all_entities = {**standard_entities, **custom_entities}

    if intent == "Order Tracking" and "ORDER_NUMBER" in all_entities:
        return f"Tracking order {all_entities['ORDER_NUMBER']}... Please wait."
    elif intent == "Refund Request" and "ORDER_NUMBER" in all_entities:
        return f"Processing refund for {all_entities['ORDER_NUMBER']}..."
    elif intent == "Tech Support" and "PRODUCT" in all_entities:
        return f"Let me assist you with your {all_entities['PRODUCT']} issue."
    else:
        return responses.get(intent, responses["Unknown"])

# 7. Execution Loop
if __name__ == "__main__":
    print("Chatbot initialized! Type 'exit' to quit.\n")
    while True:
        user_input = input("You: ").strip()
        if not user_input:
            continue
        if user_input.lower() in ["exit", "quit"]:
            print("Chatbot: Goodbye!")
            break
        print(f"Chatbot: {chatbot_response(user_input)}")
