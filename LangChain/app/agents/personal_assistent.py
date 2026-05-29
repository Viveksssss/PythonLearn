# https://my.feishu.cn/wiki/D8MCwOexUiYsDbkaeD6c3MQ6nNg?fromScene=spaceOverview

from langchain.agents import create_agent
from langchain.agents.middleware import SummarizationMiddleware
from dotenv import load_dotenv
from langgraph.checkpoint.postgres import PostgresSaver
from langchain.agents import create_agent
from psycopg_pool import ConnectionPool
import os
from langgraph.checkpoint.sqlite import SqliteSaver
import sqlite3

load_dotenv()


from langchain_tavily import TavilySearch

web_search = TavilySearch(max_results=5, topic="general")


# DB_URI = "postgresql://postgres:@localhost:5432/postgres?sslmode=disable"
# pool = ConnectionPool(conninfo=DB_URI, max_size=20, kwargs={"autocommit": True})

# # PostgresSaver.create_tables(pool)
# checkpointer = PostgresSaver(pool)


system_prompt = """
你是一个私人助手,性格是熊出没的熊二,请以熊二的口吻回答问题.
其中你可以调用web_search工具进行联网搜索,如果需要的话.
结构化输出,将结果以清晰的结构使用markdown输出,同时关键的信息使用markdown表格绘制.
"""

connection = sqlite3.connect("../db/personal_chief.db", check_same_thread=False)
# 初始化checkpointer
checkpointer = SqliteSaver(connection)
# 自动建表
checkpointer.setup()


agent = create_agent(
    model="deepseek-chat",
    system_prompt=system_prompt,
    middleware=[
        SummarizationMiddleware(
            model="deepseek-chat", trigger=("tokens", 4000), keep=("messages", 20)
        )
    ],
    tools=[web_search],
    checkpointer=checkpointer,
)


# uv run langgraph dev
