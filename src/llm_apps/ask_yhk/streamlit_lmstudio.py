# Usage (from this folder): streamlit run streamlit_lmstudio.py --server.fileWatcherType none
# Ask-me-anything on a local model in LM Studio. With a CSV loaded, the model writes one SELECT, which is run on a
# read-only in-memory table, and then words the answer.
# The older streamlit_main.py beside this one uses 2023 APIs and is kept for reference.

import os
import re
import sqlite3

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
MODEL = os.getenv("LMSTUDIO_MODEL", "openai/gpt-oss-20b")
SAMPLE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "titanic.csv")


def ask_model(messages):
    client = OpenAI(base_url=os.getenv("LMSTUDIO_BASE_URL", "http://localhost:1234/v1"), api_key="lm-studio")
    reply = client.chat.completions.create(model=MODEL, messages=messages, temperature=0, max_tokens=4096)
    return (reply.choices[0].message.content or "").strip()


def select_only(action, *args):
    """SQLite authorizer: reading through SELECT is allowed, everything else is denied."""
    allowed = (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION)
    return sqlite3.SQLITE_OK if action in allowed else sqlite3.SQLITE_DENY


def run_select(df, sql):
    """Run one model-written SELECT on the data, as table `data`."""
    conn = sqlite3.connect(":memory:")
    try:
        df.to_sql("data", conn, index=False)
        conn.set_authorizer(select_only)
        return pd.read_sql_query(sql, conn)
    finally:
        conn.close()


def extract_sql(text):
    block = re.search(r"```(?:sql)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    return (block.group(1) if block else text).strip().rstrip(";")


def ask_table(df, question):
    """Return (answer, sql). The numbers come from the query, not from the model."""
    columns = "\n".join(f'"{c}" ({t}), for example {df[c].dropna().unique()[:3].tolist()}' for c, t in df.dtypes.items())
    sql = extract_sql(ask_model([
        {"role": "system", "content": "Write one SQLite SELECT statement that answers the question. Reply with the SQL "
                                      f"only. The table is named data. Its columns:\n{columns}"},
        {"role": "user", "content": question}]))
    try:
        result = run_select(df, sql)
    except Exception as e:
        return f"The query could not be run: {e}", sql
    answer = ask_model([
        {"role": "system", "content": "State the answer to the question in one or two sentences, using only this result."},
        {"role": "user", "content": f"Question: {question}\nSQL: {sql}\nResult:\n{result.head(20).to_csv(index=False)}"}])
    return answer, sql


def main():
    st.set_page_config(page_title="AMA", page_icon=":teacher:")
    st.title("AMA - Ask Me Anything chatbot")
    st.sidebar.caption(f"Local model: {MODEL}")
    uploaded = st.sidebar.file_uploader("CSV file", type=["csv"])
    use_sample = st.sidebar.checkbox("Use the Titanic sample")
    if st.sidebar.button("Clear"):
        st.session_state.messages = []
    messages = st.session_state.setdefault("messages", [])

    df = pd.read_csv(uploaded) if uploaded else pd.read_csv(SAMPLE) if use_sample else None
    for m in messages:
        st.chat_message(m["role"]).write(m["content"])

    if question := st.chat_input("Ask a question"):
        st.chat_message("user").write(question)
        messages.append({"role": "user", "content": question})
        with st.spinner("Thinking..."):
            if df is None:
                answer = ask_model([{"role": "system", "content": "You are a helpful assistant."}] + messages)
            else:
                answer, sql = ask_table(df, question)
                st.code(sql, language="sql")
        messages.append({"role": "assistant", "content": answer})
        st.chat_message("assistant").write(answer)


if __name__ == "__main__":
    main()
