import os
import json
from typing import ClassVar
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, BaseMessage
from langchain_core.outputs import ChatResult
from typing import ClassVar, List


from pydantic import PrivateAttr
import dashscope

# Disable LangChain telemetry
os.environ["LANGCHAIN_TRACING_V2"] = "false"
os.environ["LANGCHAIN_ENDPOINT"] = "none"

class QwenChatModel(BaseChatModel):
    model_name: ClassVar[str] = "qwen-max"
    _api_key: str = PrivateAttr()
    _client_initialized: bool = PrivateAttr(default=False)

    def __init__(self, api_key=None):
        super().__init__()
        self._api_key = api_key or os.getenv("DASHSCOPE_API_KEY")
        if not self._api_key:
            raise ValueError("请提供 DashScope API Key 或设置环境变量 DASHSCOPE_API_KEY")
        dashscope.api_key = self._api_key
        self._client_initialized = True
        print("Current model: Qwen2")
    def _llm_type(self) -> str:
        return "dashscope-qwen"

    def invoke(self, prompt: str, **kwargs) -> str:
        messages = [
            {"role": "user", "content": prompt}
        ]
        print("\n=== Sent to Qwen ===")
        for msg in messages:
            print(f"[{msg['role']}]: {msg['content']}")
        print("====================\n")
        response = dashscope.Generation.call(
            model=self.model_name,
            messages=messages,
        )
        return response["output"]["text"]

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        formatted = [{"role": "user" if isinstance(m, HumanMessage) else "assistant", "content": m.content}
                     for m in messages]
        response = dashscope.Generation.call(
            model=self.model_name,
            messages=formatted,
        )
        content = response["output"]["text"]
        return ChatResult(generations=[[AIMessage(content=content)]])


from typing import ClassVar, List, Optional

import requests
import json


class LLaMA3_2ChatModel(BaseChatModel):
    model_name: ClassVar[str] = "llama3.2:latest"
    _ollama_url: str = "http://127.0.0.1:11434/api/chat"

    def __init__(self, stream=True):
        super().__init__()
        self._stream_flag = stream  # renamed attribute, normal instance variable
        print("Current model: llama3.2")
    def _llm_type(self) -> str:
        return "ollama-llama3_2"

    def invoke(self, prompt: str, on_token=None, **kwargs) -> str:
        messages = [{"role": "user", "content": prompt}]
        headers = {"Content-Type": "application/json"}
        payload = {
            "model": self.model_name,
            "messages": messages,
            "stream": self._stream_flag,  # use renamed attribute here
        }

        print("[DEBUG] Sending payload to Ollama API:")
        try:
            print(json.dumps(payload, indent=2))
        except TypeError as e:
            print(f"[DEBUG] JSON dump error: {e}")

        output = ""
        if self._stream_flag:
            try:
                with requests.post(self._ollama_url, headers=headers, json=payload, stream=True) as response:
                    for line in response.iter_lines():
                        if line:
                            data = json.loads(line.decode("utf-8"))
                            token = data.get("message", {}).get("content", "")
                            if token:
                                if on_token:
                                    on_token(token)
                                output += token
            except Exception as e:
                print(f"\n[ERROR] Streaming failed: {e}\n")
        else:
            response = requests.post(self._ollama_url, headers=headers, json=payload)
            result = response.json()
            output = result.get("message", {}).get("content", "")
            if on_token:
                on_token(output)
        return output

    def _generate(self, messages: List[BaseMessage], stop=None, run_manager=None, **kwargs) -> ChatResult:
        formatted = [
            {"role": "user" if isinstance(m, HumanMessage) else "assistant", "content": m.content}
            for m in messages
        ]
        headers = {"Content-Type": "application/json"}
        payload = {
            "model": self.model_name,
            "messages": formatted,
            "stream": False,
        }

        response = requests.post(self._ollama_url, headers=headers, json=payload)
        result = response.json()
        content = result.get("message", {}).get("content", "")
        return ChatResult(generations=[[AIMessage(content=content)]])

