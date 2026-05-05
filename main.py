import json
import os
import re
from dotenv import load_dotenv
from openai import OpenAI

from agent import CustomerServiceAgent
from op_llm_client import OllamaClient
from tools.calc import calculate
from tools.query_product_data import query_by_product_name
from tools.read_promotions import read_store_promotions

load_dotenv()

def load_config():
    with open('config.json', 'r') as f:
        return json.load(f)

def get_client(config):
    if config['bailian'].get('use_model', True):
        return OpenAI(
            api_key=os.environ.get("DASHSCOPE_API_KEY"),
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        )
    else:
        return OllamaClient()

def get_max_iterations(config):
    if config['ollama']['use_model']:
        return config['ollama']['max_iterations']
    elif config['bailian']['use_model']:
        return config['bailian']['max_iterations']
    else:
        return 10

def main():
    config = load_config()

    try:
        client = get_client(config)
        agent = CustomerServiceAgent(client, config)

    except Exception as e:
        print(f"Error initializing the AI client: {str(e)}")
        print("Please check your configuration and ensure the AI service is running.")
        return

    tools = {
        "query_by_product_name": query_by_product_name,
        "read_store_promotions": read_store_promotions,
        "calculate": calculate,
    }

    while True:
        query = input("输入您的问题或输入 '退出' 来结束: ")
        if query.lower() == "退出":
            break

        iteration = 0
        max_iterations = get_max_iterations(config)
        while iteration < max_iterations:
            try:
                result = agent(query)
                print(f"\n{'='*60}")
                print(f"[迭代 {iteration + 1}] 模型原始输出:")
                print(result)

                # 用正则表达式查找以 Action: 开头的行，格式为 Action: tool_name: arguments。
                # 只要存在匹配，就认为模型决定执行某个工具。
                action_re = re.compile('^Action: (\w+): (.*)$')
                actions = [action_re.match(a) for a in result.split('\n') if action_re.match(a)]

                if actions:
                    tool_name = actions[0].group(1)
                    tool_args = actions[0].group(2).strip()
                    print(f"[工具调用] {tool_name}({tool_args})")

                    if tool_name in tools:
                        try:
                            observation = tools[tool_name](tool_args)
                            print(f"[观察结果] {str(observation)[:200]}")
                            query = f"Observation: {observation}"

                        except Exception as e:
                            query = f"Observation: Error occurred while executing the tool: {str(e)}"
                    else:
                        query = f"Observation: Tool '{tool_name}' not found"

                elif "Answer:" in result:
                    print(f"客服回复：{result.split('Answer:', 1)[1].strip()}")
                    break
                elif result.strip():
                    print(f"客服回复：{result.strip()}")
                    break
                else:
                    query = "Observation: No valid action or answer found. Please provide a clear action or answer."

            except Exception as e:
                print(f"An error occurred while processing the query: {str(e)}")
                print("Please check your configuration and ensure the AI service is running.")
                break

            iteration += 1

        if iteration == max_iterations:
            print("Reached maximum number of iterations without a final answer.")

if __name__ == "__main__":
    main()

