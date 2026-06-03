import os
import numpy as np
import faiss
from google import genai
from google.genai import types

# Define your global model variables
GEMINI_EMBEDDING_MODEL = "gemini-embedding-001" ## 3072 dimensions used here.
GEMINI_LLM_MODEL = "gemini-2.5-flash"
# Get API key from environment variable
api_key = os.getenv("GEMINI_API_KEY")

# Initialize the modern Google GenAI Client
client = genai.Client(api_key=api_key)

class LocalHotelRAGBot:
    def __init__(self, knowledge_chunks: list[str]):
        self.chunks = knowledge_chunks
        self.dimension = 3072  # text-embedding-001 vector length
        self.index = faiss.IndexFlatIP(self.dimension)
        self._build_index()

    def _get_embedding(self, text: str) -> list[float]:
        response = client.models.embed_content(
            model=GEMINI_EMBEDDING_MODEL,
            contents=text
        )
        return response.embeddings[0].values

    def _build_index(self):
        embeddings = [self._get_embedding(chunk) for chunk in self.chunks]
        np_embeddings = np.array(embeddings).astype('float32')
        faiss.normalize_L2(np_embeddings)
        self.index.add(np_embeddings)

    def retrieve(self, query: str, k: int = 2) -> list[str]:
        query_emb = np.array([self._get_embedding(query)]).astype('float32')
        faiss.normalize_L2(query_emb)
        distances, indices = self.index.search(query_emb, k)
        
        return [self.chunks[idx] for idx, score in zip(indices[0], distances[0]) if idx != -1 and score > 0.35]

    def classify_intent(self, query: str, history_context: str) -> str:
        prompt = f"""
        Analyze the following user query and its conversation context. Classify it into exactly ONE of these categories:
        - booking_inquiry
        - amenity_question
        - complaint
        - staff_command
        - other

        Conversation Context: {history_context}
        User Query: {query}
        Respond ONLY with the category name lowercase, nothing else.
        """
        response = client.models.generate_content(
            model=GEMINI_LLM_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(temperature=0.0)
        )
        return response.text.strip().lower()

    def generate_answer(self, query: str, context_chunks: list[str], history_context: str) -> str:
        context_str = "\n---\n".join(context_chunks)
        
        system_instruction = """You are a grounded Hotel Support Bot fluent in English, Hindi, and Hinglish.
        Your primary directive is absolute truthfulness to your provided Context.

        STRICT GUARDRAILS:
        1. Rely ONLY on the clear facts stated in the Context section.
        2. NEVER invent, extrapolate, or guess hotel prices, room rates, taxes, or payment links.
        3. If the Context does not explicitly contain the answer to the user's question, you MUST reply exactly with:
           "I'm sorry, I cannot find that information in my system. Would you like me to connect you with a human staff member?"
        4. Match the user's language style. If they speak Hindi or Hinglish, reply accurately in that mode while maintaining guardrails."""

        user_content = f"Context from Hotel Database:\n{context_str}\n\nChat History:\n{history_context}\n\nUser Query: {query}"
        
        response = client.models.generate_content(
            model=GEMINI_LLM_MODEL,
            contents=user_content,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=0.0
            )
        )
        return response.text.strip()

    def handle_session(self, query: str, history: list[dict]) -> str:
        history_context = "".join([f"{turn['role']}: {turn['text']}\n" for turn in history[-4:]])
        intent = self.classify_intent(query, history_context)
        
        if intent in ['complaint', 'staff_command']:
            return "I have flagged this for our on-duty manager immediately. A human staff member will assist you shortly."
        if intent == 'other':
            return "I am optimized for hotel bookings, amenities, and room requests. How can I assist you with your stay?"

        retrieved_context = self.retrieve(query, k=2)
        if not retrieved_context:
            return "I'm sorry, I cannot find that information in my system. Would you like me to connect you with a human staff member?"

        return self.generate_answer(query, retrieved_context, history_context)

def run_hotel_cli_bot():
    hotel_kb = [
        # Core Logistics & Timings
        "The Grand Royale Hotel features an infinity pool on the 5th floor open from 6:00 AM to 10:00 PM.",
        "Complimentary breakfast buffet is served daily at the 'Spices Restaurant' from 7:00 AM to 10:30 AM.",
        "Check-in time is 3:00 PM and check-out time is 11:00 AM.",
        
        # Room Options, Specifications, and Standard Pricing Tier Structures
        "Deluxe Suites feature a King-sized bed, mini-bar, high-speed Wi-Fi, and a private balcony overlooking the city. The rate is INR 7,500 per night excluding taxes.",
        "Executive Premium Rooms offer a Queen-sized bed, dedicated workspace, and complimentary access to the lounge. The price is INR 5,000 per night plus applicable taxes.",
        "Presidential Presidential Suites include two master bedrooms, a private dining area, a hot tub, and a dedicated 24/7 butler service. The premium rate is INR 22,000 per night.",
        
        # Booking Rules, Extensions & Cancellation Policies
        "Reservations can be modified or cancelled free of charge up to 24 hours prior to the scheduled arrival date.",
        "Late check-out requests up to 2:00 PM are subject to room availability. Checking out after 2:00 PM requires booking an extra night at the standard base room rate.",
        "A valid government-issued photo ID (Aadhar Card, Passport, or Driving License) is mandatory for all guests during check-in.",
        
        # Food, Dining & Room Service 
        "In-room dining and room service (khaana order karne ke liye) is operational 24/7. Dial 4 from your room intercom to order.",
        "The 'Royal Cafe' located in the main lobby serves specialty coffee, tea, and fresh bakery items from 11:00 AM to 11:00 PM.",
        "Pure vegetarian and Jain food options are available upon request at the Spices Restaurant during breakfast hours.",
        
        # Amenities, Gym & Wi-Fi
        "Our fully equipped Fitness Center / Gym is located on the ground floor next to the lobby and is open 24 hours a day for all house guests.",
        "High-speed wireless internet (Wi-Fi) is complimentary across the entire hotel property. Select 'Grand_Royale_Guest' and log in using your room number and last name.",
        "Complimentary secure valet parking is available for all staying guests at the main entrance porch area.",
        
        # Logistics, Travel & Location Information
        "We provide direct airport shuttle transfer services. Guests must reserve a shuttle seat with the front desk team at least 24 hours in advance.",
        "The Grand Royale Hotel is located in the heart of Ahmedabad, just 15 minutes away from the Sabarmati Riverfront and 25 minutes from the airport.",
        "Laundry, dry cleaning, and ironing services are available daily. Items collected before 10:00 AM will be returned by 7:00 PM the same day."
    ]

    print("Initializing FAISS Vector Database and indexing knowledge base...")
    bot = LocalHotelRAGBot(hotel_kb)
    
    chat_history = [] 
    
    print("\n" + "="*60)
    print("WELCOME TO THE HOTEL BOT")
    print("Type your questions below. Type '/bye' to exit the chat.")
    print("="*60 + "\n")

    while True:
        try:
            user_input = input("Customer: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n\nBot: Goodbye! Have a wonderful stay.")
            break

        if user_input.lower() == '/bye':
            print("\nBot: Thank you for chatting with us. Alvida!")
            break

        if not user_input:
            continue

        bot_response = bot.handle_session(user_input, chat_history)

        print(f"Bot: {bot_response}")
        print("-" * 50)

        chat_history.append({"role": "user", "text": user_input})
        chat_history.append({"role": "model", "text": bot_response})

# Kick off the execution loop
run_hotel_cli_bot()
