# """Module to create falcon pipeline, accept user input, and generate outputs"""

# import streamlit as st
# from transformers import AutoTokenizer
# import transformers
# import torch


# model =  "tiiuae/falcon-40b-instruct" #"tiiuae/falcon-7b-instruct"
# tokenizer = AutoTokenizer.from_pretrained(model)


# def create_pipeline():
    # """Function to create a falcon pipeline"""
    # pipeline = transformers.pipeline(
        # "text-generation",
        # model=model,
        # tokenizer=tokenizer,
        # torch_dtype=torch.bfloat16,
        # trust_remote_code=True,
        # device_map="auto",
    # )
    # return pipeline

import os
import streamlit as st
from openai import OpenAI

# Local model served by LM Studio
client = OpenAI(base_url=os.getenv("LMSTUDIO_BASE_URL", "http://localhost:1234/v1"), api_key="lm-studio")
MODEL = os.getenv("LMSTUDIO_MODEL", "openai/gpt-oss-20b")

def generate_response(prompt):
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": "You are a helpful general assistant."},
            {"role": "user", "content": prompt}
        ],
        temperature=0.7,
        max_tokens=2048
    )
    return response.choices[0].message.content.strip()

def get_text():
    return st.text_input("You:", "", key="input")
