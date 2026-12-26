# """An NLP based search engine module to interact with open source knowledge graphs"""
# from langchain.chat_models import ChatOpenAI
# from langchain.chains import GraphCypherQAChain
# # os.environ['OPENAI_API_KEY'] = st.secrets["key"]
# class GenerateCypher:
    # def __init__(self, url:str, username:str, password:str) -> None:

        # self.chain = GraphCypherQAChain.from_llm(
            # ChatOpenAI(temperature=0),
            # graph=graph,
            # verbose=True,
           # )
    # def search(self, query: str) -> str:
        # return self.chain.run(query)
               
import os
import streamlit as st
from langchain_community.graphs import Neo4jGraph
from openai import OpenAI

# Local model served by LM Studio
client = OpenAI(base_url=os.getenv("LMSTUDIO_BASE_URL", "http://localhost:1234/v1"), api_key="lm-studio")
MODEL = os.getenv("LMSTUDIO_MODEL", "openai/gpt-oss-20b")

class GenerateCypher:
    def __init__(self, url: str, username: str, password: str) -> None:
        self.graph = Neo4jGraph(
            url=url,
            username=username,
            password=password
        )

    def generate_cypher_query(self, question: str) -> str:
        """
        Generate a Cypher query from the user's natural language question with the local model.
        """
        system_prompt = "You are an assistant that converts biomedical natural language questions into Cypher queries for a Neo4j graph database."
        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": question}
            ],
            temperature=0.2,
            max_tokens=2048  # reasoning models spend part of this before the answer
        )
        return response.choices[0].message.content.strip()

    def search(self, query: str) -> str:
        cypher = self.generate_cypher_query(query)
        try:
            result = self.graph.query(cypher)
            return f"Cypher: {cypher}\n\nResult:\n{result}"
        except Exception as e:
            return f"Cypher Query:\n{cypher}\n\nError running query: {str(e)}"

def generate_response(prompt):
    # Needs a running Neo4j server and the neo4j package
    url = os.getenv("NEO4J_URI", "bolt://localhost:7687")
    username = os.getenv("NEO4J_USERNAME", "neo4j")
    password = os.getenv("NEO4J_PASSWORD", "")

    search_engine = GenerateCypher(url, username, password)
    message = search_engine.search(prompt)
    return message

def get_text():
    return st.text_input("You:", "", key="input")
