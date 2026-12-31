import random
import re
import time
import numpy as np
import pandas as pd
import vk_api
from vk_api.bot_longpoll import VkBotLongPoll, VkBotEventType
from vk_api.keyboard import VkKeyboard, VkKeyboardColor
from vk_api.exceptions import ApiError

TOKEN = "vk1.a.I_Q6w6hfL6ohGKus9pxEYMr3Bozhs2sXarvHvLL-K9nD2EwtUqeh7OuVHVhd1ISnVGUAs_80VBkAjRZ2Y-vAF8MCjW8YUJppi3jFVnidLdlcjAmjz7cc7xV-es8e4hec_MnsMhpempSeVJOaURDrblykL0vAOjlHjg8lyhWxhj_UfwWO0bExPVdQR9bKI1zWujKjs1wcHaKQ8tRma39xgQ"
GROUP_ID = 243809386

ALLOWED_NUMS = {1, 2, 3, 4, 5, 6, 7}

vk_session = vk_api.VkApi(token=TOKEN)
vk = vk_session.get_api()

df = pd.read_csv("oge_history_clean.csv", low_memory=False)
df = df[df["answer"].notna() & (df["answer"].astype(str).str.strip() != "")].copy()
df["answer"] = df["answer"].astype(str).str.strip().str.strip("&")
df = df[df["answer"] != ""]

dates_df = pd.read_csv("termini.csv", encoding="utf-8-sig")
dates_df["Класс"] = dates_df["Класс"].astype(str).str.strip()

HINTS = {
    1: "Введи ответ (например: 123 или 1 2 3)",
    2: "Введи ответ (например: 1234 или 1 2 3 4)",
    3: "Введи ответ (например: Опричнина или: земский собор)",
    4: "Введи 2 номера ответа (например: 12 или 1 2)",
    5: "Введи 1 номер ответа (например: 3)",
    6: "Введи сначала тезис, а справа от него факт, соответствующий ему (например: 2 3 4 1, или 2341)",
    7: "Соотнеси начало суждения (от 1 к 3) с их завершением (например: первая цифра ответа это номер подходящего завершения, пример: 123 или 1 2 3)",
}


def norm(s):
    s = "" if s is None else str(s).strip().lower().replace("ё", "е")
    return re.sub(r"[^a-zа-я0-9]", "", s)


def check(u, c):
    cu = norm(u)
    if not cu:
        return False
    for v in str(c).split("|"):
        cv = norm(v)
        if cv and cu == cv:
            return True
    return False


def get_words(text):
    words = re.findall(r"[а-яa-z0-9]+", str(text).lower().replace("ё", "е"))
    return [w[:5] if len(w) > 5 else w for w in words]


date_vocab = {}
for ev in dates_df["Событие"]:
    for w in get_words(ev):
        if w not in date_vocab:
            date_vocab[w] = len(date_vocab)


def to_vec(text):
    v = np.zeros(len(date_vocab))
    for w in get_words(text):
        if w in date_vocab:
            v[date_vocab[w]] = 1
    return v


def cosine_similarity(v1, v2):
    return float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-10))


def kb(buttons, one_time=False):
    k = VkKeyboard(one_time=one_time)
    for i, (txt, col) in enumerate(buttons):
        if i:
            k.add_line()
        k.add_button(txt, color=col)
    return k.get_keyboard()


def task_kb():
    k = VkKeyboard(one_time=False)
    rows = [
        ["1", "2", "3", "4"],
        ["5", "6", "7"],
    ]
    for r_idx, row in enumerate(rows):
        if r_idx:
            k.add_line()
        for t in row:
            k.add_button(t, color=VkKeyboardColor.PRIMARY)
    k.add_line()
    k.add_button("Назад в меню", color=VkKeyboardColor.SECONDARY)
    return k.get_keyboard()


def class_kb():
    k = VkKeyboard(one_time=False)
    k.add_button("6 класс", color=VkKeyboardColor.PRIMARY)
    k.add_line()
    k.add_button("7 класс", color=VkKeyboardColor.PRIMARY)
    k.add_line()
    k.add_button("8 класс", color=VkKeyboardColor.PRIMARY)
    k.add_line()
    k.add_button("Назад в меню", color=VkKeyboardColor.SECONDARY)
    return k.get_keyboard()


start_kb = kb([("Начать", VkKeyboardColor.PRIMARY)], True)

main_kb = kb([
    ("Решать задания из ОГЭ", VkKeyboardColor.POSITIVE),
    ("Проверка знания дат", VkKeyboardColor.SECONDARY),
    ("Проверка знания терминов", VkKeyboardColor.SECONDARY),
])

stop_kb = kb([("Закончить тренировку", VkKeyboardColor.NEGATIVE)])


def send(uid, text, keyboard=None):
    if len(text) > 4000:
        text = text[:3990] + "\n... (обрезано)"
    params = {
        "user_id": uid,
        "message": text,
        "random_id": random.randint(1, 2**31 - 1),
    }
    if keyboard:
        params["keyboard"] = keyboard
    try:
        vk.messages.send(**params)
    except ApiError as e:
        print(f"API error {uid}: {e}")


started = set()
state = {}


def get_task(n, last_q=None):
    sub = df[df["task_number"].astype(float) == float(n)]
    if sub.empty:
        return None
    if len(sub) > 1 and last_q:
        filtered = sub[sub["question"] != last_q]
        if not filtered.empty:
            sub = filtered
    row = sub.sample(1).iloc[0]
    return {"question": row["question"], "answer": row["answer"]}


def pretty_answer(ans):
    first = str(ans).split("|")[0]
    return re.sub(r"\s+", " ", first.replace("&", " ")).strip()


def send_task(uid, n):
    st = state.get(uid, {})
    last_q = st.get("task", {}).get("question")
    t = get_task(n, last_q)
    if not t:
        send(uid, f"Заданий №{n} нет. Выбери другой номер.", task_kb())
        return
    state[uid] = {"mode": "solving", "n": n, "task": t}
    hint = HINTS.get(n, "Введи ответ сообщением")
    send(uid, f"Задание №{n}:\n\n{t['question']}\n\n{hint}.", stop_kb)


def send_date(uid, cls, last_date=None):
    sub = dates_df[dates_df["Класс"] == cls]
    if sub.empty:
        send(uid, "Нет дат для этого класса.", main_kb)
        state.pop(uid, None)
        return
    if len(sub) > 1 and last_date:
        sub2 = sub[sub["Дата"] != last_date]
        if not sub2.empty:
            sub = sub2
    row = sub.sample(1).iloc[0]
    state[uid] = {"mode": "dates_quiz", "cls": cls, "row": row}
    send(uid, f"Дата: {row['Дата']}\n\nНапиши, какое событие произошло.", stop_kb)


def handle(e):
    uid = e.message.from_id
    text = (e.message.text or "").strip()

    if text.lower() == "начать":
        started.add(uid)
        send(uid, "Привет! Выбери, что тебя интересует.", main_kb)
        return

    if uid not in started:
        send(uid, "Нажми «Начать» 👇", start_kb)
        return

    if text == "Решать задания из ОГЭ":
        state[uid] = {"mode": "await"}
        send(uid, "Выбери номер задания на клавиатуре (доступны: 1-7).", task_kb())
        return

    if text == "Проверка знания дат":
        state[uid] = {"mode": "dates_class"}
        send(uid, "За какой класс проверяем даты?", class_kb())
        return

    if text == "Закончить тренировку":
        state.pop(uid, None)
        send(uid, "Тренировка остановлена.", main_kb)
        return

    if text == "Проверка знания терминов":
        send(uid, "Скоро будет", main_kb)
        return

    st = state.get(uid, {})

    if st.get("mode") == "await":
        if text == "Назад в меню":
            state.pop(uid, None)
            send(uid, "Главное меню.", main_kb)
            return
        if not text.isdigit() or int(text) not in ALLOWED_NUMS:
            send(uid, "Выбери номер задания с клавиатуры (доступны: 1-7).", task_kb())
            return
        send_task(uid, int(text))
        return

    if st.get("mode") == "solving":
        t, n = st["task"], st["n"]
        if check(text, t["answer"]):
            msg = "✅ Верно!"
        else:
            msg = f"❌ Неверно. Правильный ответ: {pretty_answer(t['answer'])}"
        send(uid, f"{msg}\n\nСледующее задание №{n}:", stop_kb)
        send_task(uid, n)
        return

    if st.get("mode") == "dates_class":
        if text == "Назад в меню":
            state.pop(uid, None)
            send(uid, "Главное меню.", main_kb)
            return
        m = re.search(r"[678]", text)
        if not m:
            send(uid, "Выбери класс кнопкой ниже.", class_kb())
            return
        cls = m.group(0)
        send_date(uid, cls)
        return

    if st.get("mode") == "dates_quiz":
        if not get_words(text):
            send(uid, "Напиши событие текстом.", stop_kb)
            return
        row = st["row"]
        cls = st["cls"]
        sim = cosine_similarity(to_vec(text), to_vec(row["Событие"]))
        if sim >= 0.5:
            send(uid, f"✅ Верно! ({round(sim * 100)}%)\n{row['Событие']}")
        else:
            send(uid, f"❌ Неверно. Правильный ответ: {row['Событие']}")
        send_date(uid, cls, row["Дата"])
        return

    send(uid, "Не особо вас понял 😅", main_kb)


def main():
    print("Бот запущен...")
    while True:
        try:
            lp = VkBotLongPoll(vk_session, GROUP_ID)
            for e in lp.listen():
                if e.type == VkBotEventType.MESSAGE_NEW and e.from_user:
                    try:
                        handle(e)
                    except Exception as ex:
                        print(f"Handle error: {ex}")
        except Exception as ex:
            print(f"LongPoll error: {ex}. Переподключение через 3 сек...")
            time.sleep(3)


if __name__ == "__main__":
    main()