
import ollama
import numpy as np
from pathlib import Path

# ==========================================
# 1. ตั้งค่าระบบ
# ==========================================

EMBED_MODEL = "embeddinggemma:latest"
LLM_MODEL = "gemma:2b"

TOP_K = 3
THRESHOLD = 0.35

BASE_DIR = Path(__file__).resolve().parent.parent
KNOWLEDGE_FILE = BASE_DIR / "data" / "knowledge.txt"


# ==========================================
# 2. โหลดคลังความรู้
# ==========================================

def load_knowledge():
    print("กำลังโหลดคลังความรู้เกี่ยวกับโน้ตบุ๊ก...")

    if not KNOWLEDGE_FILE.exists():
        raise FileNotFoundError(
            f"ไม่พบไฟล์คลังความรู้: {KNOWLEDGE_FILE}"
        )

    with open(KNOWLEDGE_FILE, "r", encoding="utf-8") as file:
        knowledge = [
            line.strip()
            for line in file
            if line.strip()
        ]

    print(
        f"Laptop Expert AI พร้อมใช้งาน! "
        f"โหลดข้อมูลทั้งหมด {len(knowledge)} รายการ"
    )

    return knowledge


# ==========================================
# 3. สร้าง Embedding
# ==========================================

def get_embedding(text):
    response = ollama.embeddings(
        model=EMBED_MODEL,
        prompt=text
    )

    return np.array(response["embedding"], dtype=np.float32)


# ==========================================
# 4. คำนวณ Cosine Similarity
# ==========================================

def cosine_similarity(vec1, vec2):
    denominator = (
        np.linalg.norm(vec1) * np.linalg.norm(vec2)
    )

    if denominator == 0:
        return 0.0

    return float(np.dot(vec1, vec2) / denominator)


# ==========================================
# 5. เตรียมคลังความรู้
# ==========================================

def prepare_knowledge(knowledge):
    knowledge_vectors = []

    for item in knowledge:
        vector = get_embedding(item)
        knowledge_vectors.append(vector)

    return knowledge_vectors


# ==========================================
# 6. ค้นหาข้อมูลด้วย Semantic Search
# ==========================================

def semantic_search(question, knowledge, knowledge_vectors):

    question_vector = get_embedding(question)

    results = []

    for item, vector in zip(knowledge, knowledge_vectors):

        score = cosine_similarity(
            question_vector,
            vector
        )

        results.append((score, item))

    results.sort(
        key=lambda x: x[0],
        reverse=True
    )

    return results[:TOP_K]


# ==========================================
# 7. สร้างคำตอบจาก AI
# ==========================================

def generate_answer(question, results):

    # เลือกเฉพาะข้อมูลที่ผ่าน Threshold
    filtered_results = [
        (score, item)
        for score, item in results
        if score >= THRESHOLD
    ]

    if not filtered_results:
        return (
            "ขออภัยครับ ไม่พบข้อมูลที่เกี่ยวข้องกับโน้ตบุ๊ก "
            "กรุณาถามเกี่ยวกับโน้ตบุ๊กเพิ่มเติมนะครับ"
        )

    # ส่งข้อมูลที่ค้นพบให้ AI
    context = "\n".join(
        f"- {item}"
        for score, item in filtered_results
    )

    system_prompt = """
คุณคือ Laptop Expert AI
ผู้ช่วยให้ความรู้เกี่ยวกับโน้ตบุ๊ก

ข้อกำหนดในการตอบคำถาม:

1. ตอบเป็นภาษาไทยเท่านั้น
2. ใช้ข้อมูลจากข้อมูลอ้างอิงที่ได้รับเท่านั้น
3. เลือกเฉพาะข้อมูลที่เกี่ยวข้องกับคำถาม
4. ห้ามนำข้อมูลคนละหัวข้อมาปะปนกัน
5. ห้ามแต่งข้อมูลหรือสร้างคำแนะนำที่ไม่มีในข้อมูลอ้างอิง
6. ห้ามใช้คำที่ไม่มีความหมายหรือคำผิดเพี้ยน
7. ตอบให้ตรงประเด็น กระชับ และเข้าใจง่าย
8. หากข้อมูลไม่เพียงพอ ให้แจ้งว่าไม่มีข้อมูลเพียงพอ
9. ไม่ต้องกล่าวถึงข้อมูลอ้างอิงที่ไม่เกี่ยวข้องกับคำถาม
10. ห้ามตอบเรื่องอื่นนอกเหนือจากหัวข้อโน้ตบุ๊ก

ตรวจสอบความเกี่ยวข้องของข้อมูลก่อนตอบทุกครั้ง
"""

    user_prompt = f"""
คำถาม: {question}

ข้อมูลอ้างอิง:
{context}

โปรดตอบคำถามโดยเลือกใช้เฉพาะข้อมูลที่เกี่ยวข้อง
ห้ามนำข้อมูลอื่นที่ไม่เกี่ยวข้องมาตอบ
"""

    try:
        response = ollama.chat(
            model=LLM_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": system_prompt
                },
                {
                    "role": "user",
                    "content": user_prompt
                }
            ],
            options={
                "temperature": 0,
                "num_predict": 200
            }
        )

        answer = response["message"]["content"].strip()

        return answer

    except Exception as error:
        return f"เกิดข้อผิดพลาดในการสร้างคำตอบ: {error}"


# ==========================================
# 8. ระบบถามตอบ Laptop Expert AI
# ==========================================

def ask_question(question, knowledge, knowledge_vectors):

    print("\n--- ผลลัพธ์จาก Semantic Search (Top-K) ---")

    results = semantic_search(
        question,
        knowledge,
        knowledge_vectors
    )

    for score, item in results:
        print(f"[{score:.4f}] {item}")

    # แสดงข้อมูลที่ผ่าน Threshold
    filtered_results = [
        (score, item)
        for score, item in results
        if score >= THRESHOLD
    ]

    print("\n--- ข้อมูลที่ผ่าน Threshold ---")

    if filtered_results:

        for score, item in filtered_results:
            print(f"[{score:.4f}] {item}")

    else:
        print("ไม่พบข้อมูลที่ผ่านเกณฑ์")

    # สร้างคำตอบ
    answer = generate_answer(
        question,
        results
    )

    print("\n--- คำตอบจาก Laptop Expert AI ---")
    print(answer)
    print("-" * 48)


# ==========================================
# 9. เริ่มต้นใช้งานระบบ
# ==========================================

def main():

    print("=" * 50)

    try:
        knowledge = load_knowledge()

        print("=" * 50)

        print("กำลังสร้าง Embedding...")
        knowledge_vectors = prepare_knowledge(knowledge)

        print("เตรียมระบบเรียบร้อยแล้ว!")

        print("=" * 50)

        while True:

            question = input(
                "\n💻 ถาม Laptop Expert AI : "
            ).strip()

            if question.lower() in [
                "exit",
                "quit",
                "ออก"
            ]:
                print("ปิดการใช้งาน Laptop Expert AI")
                break

            if not question:
                print("กรุณาพิมพ์คำถามก่อนครับ")
                continue

            ask_question(
                question,
                knowledge,
                knowledge_vectors
            )

    except Exception as error:
        print(f"\nเกิดข้อผิดพลาด: {error}")


if __name__ == "__main__":
    main()
