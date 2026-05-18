from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
import re
import os
import pandas as pd
import faiss
from sentence_transformers import SentenceTransformer
import google.generativeai as genai

app = FastAPI(title="LUminous AI Chatbot Backend")

# ---------------- ১. CORS সেটআপ ----------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------- ২. কোল্যাবের TRAINED BRAIN লোড করা ----------------

# ক. ডাটাবেজ লোড করা
CSV_PATH = "LUminous - Sheet1.csv"
if not os.path.exists(CSV_PATH):
    raise FileNotFoundError(f"Error: '{CSV_PATH}' file missing in your directory!")

df = pd.read_csv(CSV_PATH)

# খ. তোমাদের তৈরি করা টেক্সট ক্লিনিং ফাংশন (Banglish Mapping সহ)
def pro_clean(text):
    if pd.isna(text): return ""
    text = str(text).lower().strip()
    text = re.sub(r'[^a-z0-9\s\+]', '', text)
    replacements = {"koto": "how much", "khoroch": "cost", "bhorit": "admission", "vahara": "transport"}
    for k, v in replacements.items():
        text = text.replace(k, v)
    return " ".join(text.split())

df['Cleaned_Question'] = df['Question (Variations)'].apply(pro_clean)

# গ. SBERT এবং FAISS ইনডেক্স মেমোরিতে জেনারেট করা
embed_model = SentenceTransformer('all-MiniLM-L6-v2')
sentences = df['Cleaned_Question'].tolist()
embeddings = embed_model.encode(sentences).astype('float32')
faiss.normalize_L2(embeddings)

index = faiss.IndexFlatIP(embeddings.shape[1])
index.add(embeddings)

# ঘ. Gemini API সেটআপ (রেন্ডার এনভায়রনমেন্ট ভেরিয়েবল ব্যাকআপসহ)
# রেন্ডার পোর্টালে ডিরেক্ট 'GEMINI_API_KEY' সেট করলে এটি সেখান থেকে নিবে, না পেলে নিচের হার্ডকোডেড কি-টি কাজ করবে।
API_KEY = os.getenv("GEMINI_API_KEY", "AIzaSyCOFoSxCNkrTp_b3mvPaa5zhMrv55Nkrjw")
genai.configure(api_key=API_KEY)
llm_model = genai.GenerativeModel('gemini-pro-latest')

print("✅ SUCCESS: LUminous Vector Engine and AI Brain successfully loaded in memory!")


# ---------------- ৩. ডাটা স্কিমা এবং চ্যাট এন্ডপয়েন্ট ----------------
class ChatInput(BaseModel):
    message: str

@app.post("/chat")
def chat_endpoint(data: ChatInput):
    user_input = data.message
    try:
        # ১. ইনপুট ক্লিনিং
        cleaned_q = pro_clean(user_input)
        
        # ২. ভেক্টর সার্চ
        q_vec = embed_model.encode([cleaned_q]).astype('float32')
        faiss.normalize_L2(q_vec)
        D, I = index.search(q_vec, 1)
        score = float(D[0][0])

        # তোমাদের সেট করা ০.৭৫ থ্রেশহোল্ড গার্ডরেল
        if score >= 0.75:
            context_answer = df.iloc[I[0][0]]['Answer']
            
            # ক্যাটাগরি কলাম যদি সিএসভিতে থাকে তবে সেটি নিবে, নয়তো জেনারেক 'University Info' দেখাবে
            category = df.iloc[I[0][0]]['category'] if 'category' in df.columns else "University Info"
            
            # ৩. জেমিনি কন্টেন্ট জেনারেশন (উইথ লোকাল ফালব্যাক)
            try:
                prompt = f"""
                You are 'Leading University AI Assistant'.
                Answer strictly based on this context.
                Context: {context_answer}
                User Query: {user_input}
                """
                response = llm_model.generate_content(prompt)
                bot_reply = response.text
                status = "LLM Augmented Mode"
            except Exception as gemini_err:
                # জেমিনি সার্ভার লিমিট বা ডাউন থাকলে সরাসরি ডাটাবেজের উত্তর পাস করবে (সিস্টেম ক্র্যাশ করবে না)
                bot_reply = context_answer
                status = "Local Vector-DB Mode (API Fallback)"
                
            return {
                "answer": bot_reply,
                "category": category,
                "score": f"{score:.2f}",
                "status": status
            }
        else:
            return {
                "answer": "⚠️ Sorry, I don't have enough info on that query. I specialize strictly in Leading University helpdesk topics.",
                "category": "Out of Scope",
                "score": f"{score:.2f}",
                "status": "Blocked"
            }
            
    except Exception as e:
        return {
            "answer": f"Backend Error: {str(e)}", 
            "category": "Error", 
            "score": "0.00", 
            "status": "Crash"
        }


# ---------------- ৪. স্ট্যাটিক ফাইল ও মেইন রুট হোস্টিং ----------------
# এই কোডটি তোমাদের static/index.html ফাইলটিকে ওয়েবসাইটের মেইন হোমপেজ হিসেবে সার্ভ করবে
if os.path.exists("static"):
    app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/")
def read_root():
    if os.path.exists(os.path.join("static", "index.html")):
        return FileResponse(os.path.join("static", "index.html"))
    return {"message": "Welcome to LUminous AI. Frontend HTML file not found in 'static' folder!"}