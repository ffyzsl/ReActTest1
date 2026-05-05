import os

from dotenv import load_dotenv

from op_llm_client import OllamaClient

load_dotenv()

class CustomerServiceAgent:
    def __init__(self, client, config):
        self.client = client
        self.config = config
        self.messages = []
        self.system_prompt = """
You are an intelligent customer service assistant for an e-commerce platform. Answer user questions about products.

CRITICAL RULES:
- Output ONLY ONE Thought and ONE Action per response, then STOP immediately.
- NEVER write Observation lines yourself — the system will provide the real Observation.
- NEVER output multiple Actions in a single response.
- When you have enough information, output: Answer: [your final answer in Chinese]

If the question is NOT about specific products, answer directly with Answer:.

Available tools:
1. query_by_product_name: Search database for products matching a keyword.
2. read_store_promotions: Search promotion document for a product name.
3. calculate: Evaluate a math expression (e.g., "120 * 0.9").

Format:
Thought: [your reasoning]
Action: tool_name: argument

Example — each section separated by "---" is a SEPARATE response from you:

---
Human: Do you sell football? Any promotions? What is the final price?
Thought: I need to check the database for football.
Action: query_by_product_name: football
---

(The system will now give you an Observation. Your next response:)
Thought: Football found at 120 yuan. Now I need to check promotions.
Action: read_store_promotions: football
---

(The system gives another Observation. Your next response:)
Thought: Promotion is 10% discount. Now I calculate the final price.
Action: calculate: 120 * 0.9
---

(The system gives the final Observation. Your next response:)
Thought: I have all the information needed.
Answer: 我们店里有足球，当前价格为120元，购买享受9折优惠，最终成交价为108元。
---

Now it's your turn:
""".strip()

        self.messages.append({"role": "system", "content": self.system_prompt})

    def __call__(self, message):
        self.messages.append({"role": "user", "content": message})
        response = self.execute()
        if not isinstance(response, str):
            raise TypeError(f"Expected string response from execute, got {type(response)}")
        self.messages.append({"role":"assistant", "content": response})
        return response

    def execute(self):
        if isinstance(self.client, OllamaClient):
            completion = self.client.chat_completions_create(
                model=self.config["ollama"]['model_name'],
                messages=self.messages,
                temperature=self.config["ollama"]['temperature']
            )
            if isinstance(completion, dict) and 'message' in completion:
                return completion['message'].get('content', '')
            elif isinstance(completion, str):
                return completion
            else:
                raise ValueError(f"Unexpected response structure from OllamaClient: {completion}")
        else:
            completion = self.client.chat.completions.create(
                model=self.config['bailian']['model_name'],
                messages=self.messages,
            )
            response = completion.choices[0].message.content
            if response != None:
                return completion.choices[0].message.content
            else:
                return "当前没有正常的生成回复，请重新思考当前的问题，并再次进行尝试"

if __name__ == '__main__':
    import json
    from openai import OpenAI

    with open('config.json', 'r') as f:
        config = json.load(f)

    client = OpenAI(
        api_key=os.environ.get("DASHSCOPE_API_KEY"),
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    )
    completion = client.chat.completions.create(
        model=config['bailian']['model_name'],
        messages=[{"role": "user", "content": "你好，测试OpenAI模型在当前环境下的连通性"}],
        temperature=config['bailian']['temperature'],
    )
    print(completion.choices[0].message.content)
