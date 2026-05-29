import os
from dotenv import load_dotenv

load_dotenv()


from llama_index.core import VectorStoreIndex, SimpleDirectoryReader

# 读取本地文档
reader = SimpleDirectoryReader(
    input_dir="./data",
    required_exts=[".pdf"],
    recursive=True
)
reader = SimpleDirectoryReader("./data")
documents_origin = reader.load_data()


from pprint import pprint
import sys

for doc in documents_origin:
    print(f"字符数: {len(doc.text)}")
    
    # 完整打印，不省略
    sys.stdout.write(doc.text[:2000])  # 前2000字符
    print("\n" + "="*80)