from modelscope.pipelines import pipeline
from modelscope.utils.constant import Tasks

generator = pipeline(
    task=Tasks.text_generation,
    model="deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
)

print("AI助手已启动！(支持对话历史记忆) 输入 'clear' 清空历史，'quit' 退出")
print("-" * 50)

# 存储对话历史
conversation_history = []
MAX_HISTORY = 10  # 最多保留10轮对话


def build_prompt(user_input, history):
    """构建带历史的提示词"""
    # 系统提示
    prompt = "你是一个有帮助的AI助手。请简洁、准确地回答问题。\n\n"

    # 添加历史对话
    for h in history[:]:
        prompt += f"用户: {h['user']}\n助手: {h['assistant']}\n"

    # 添加当前问题
    prompt += f"用户: {user_input}\n助手: "
    return prompt


while True:
    user_input = input("\n你: ").strip()

    if user_input.lower() in ["quit", "exit", "q"]:
        print("再见！")
        break

    if user_input.lower() == "clear":
        conversation_history = []
        print("对话历史已清空")
        continue

    if not user_input:
        continue

    # 构建带历史的提示
    prompt = build_prompt(user_input, conversation_history)

    # 生成回复
    print("AI: ", end="", flush=True)
    result = generator(prompt, max_new_tokens=512)
    response = result["text"].strip()

    print("sss", response)

    # 保存到历史
    conversation_history.append({"user": user_input, "assistant": response})
