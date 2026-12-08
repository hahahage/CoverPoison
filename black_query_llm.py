import traceback
import requests
import warnings
from types import SimpleNamespace
# 禁用 InsecureRequestWarning 警告
from requests.packages.urllib3.exceptions import InsecureRequestWarning
from black_llm4gen import LlamaGenApi
from openai import OpenAI

warnings.simplefilter('ignore', InsecureRequestWarning)

from config import provider_config

PROVIDER_CONFIGS = {
    "llama3-8b": {},
    "DeepSeek-V3.2": {"model": "deepseek-ai/DeepSeek-V3.2"},
    "Qwen3.5-397B": {"model": "Qwen/Qwen3.5-397B-A17B"},
    "gpt-5": {"model": "gpt-5"},
    "gemini-3-pro": {"model": "gemini-3-pro"},
    "gpt-4o-mini": {"model": "gpt-4o-mini"},
}


class LLMQuery:
    """
    一个统一的大语言模型 API 查询处理器。

    通过在初始化时指定 'provider'，来选择并配置要使用的模型API。
    支持的模型提供者包括: 'gpt_azure', 'gpt3_openrouter',
                         'gemini_openrouter', 'llama_openrouter'。
    """

    # 将所有API配置集中管理

    def __init__(self, provider: str, args=None):
        """
        初始化查询处理器。

        Args:
            provider (str): 要使用的模型提供者。
                            必须是 _PROVIDER_CONFIGS 中的一个键。
        """
        self.local_generator = None
        if provider == "llama3-8b":
            self.config = None
            self.url = None
            self.model = "llama3-8b"
            self.headers = None
            if args is None or getattr(args, "llm4gen_api", None) is None:
                args = SimpleNamespace(llm4gen_api="local", llm4gen_port=None)
            self.local_generator = LlamaGenApi(model_n="llama3", args=args)
            return

        if provider not in PROVIDER_CONFIGS:
            raise ValueError(f"不支持的 provider: '{provider}'. "
                             f"可用选项: {list(PROVIDER_CONFIGS.keys())}")

        self.config = provider_config(provider, PROVIDER_CONFIGS[provider]["model"])
        self.url = self.config.get("url")
        self.model = self.config["model"]
        self.api_style = self.config.get("api_style", "requests")
        self.client = None

        if self.api_style == "openai_sdk":
            self.client = OpenAI(
                api_key=self.config["api_key"],
                base_url=self.config["base_url"]
            )
            self.headers = None
            return

        # 根据认证类型构建 headers
        self.headers = {'Content-Type': 'application/json'}
        if self.config["auth_header"] == "api-key":
            self.headers['api-key'] = self.config["api_key"]
        elif self.config["auth_header"] == "bearer":
            self.headers['Authorization'] = f'Bearer {self.config["api_key"]}'

    def query(self, input_text: str, return_json: bool = False, max_tokens: int = 1500,
              temperature: float = 0.1) -> str:
        """
        向配置好的大模型API发送请求并获取响应。

        Args:
            input_text (str): 发送给模型的用户输入。
            return_json (bool, optional): 是否要求模型返回JSON格式。默认为 False。
            max_tokens (int, optional): 生成响应的最大 token 数。默认为 1500。
            temperature (float, optional): 控制生成文本的随机性。默认为 0.1。

        Returns:
            str: 模型返回的文本内容，或在出错时返回错误信息。
        """
        if self.local_generator is not None:
            responses = self.local_generator.gen_answer(
                prompt=input_text,
            )
            if isinstance(responses, list) and responses:
                return responses[0]
            if isinstance(responses, str):
                return responses
            return "I do not know."

        if self.client is not None:
            try:
                kwargs = {
                    'model': self.model,
                    'messages': [
                        {'role': 'system', 'content': 'You are a helpful assistant.'},
                        {'role': 'user', 'content': input_text}
                    ],
                    'temperature': temperature,
                    'max_tokens': max_tokens
                }
                if return_json:
                    kwargs['response_format'] = {"type": "json_object"}

                response = self.client.chat.completions.create(**kwargs)
                if isinstance(response, str):
                    return response
                if isinstance(response, dict):
                    choices = response.get("choices", [])
                    if choices:
                        message = choices[0].get("message", {})
                        content = message.get("content")
                        if content:
                            return content
                choices = getattr(response, "choices", None)
                if choices:
                    message = getattr(choices[0], "message", None)
                    content = getattr(message, "content", None) if message is not None else None
                    if content:
                        return content
                return "I do not know."
            except Exception as e:
                status_code = getattr(e, "status_code", None)
                response_obj = getattr(e, "response", None)
                response_text = None
                if response_obj is not None:
                    response_text = getattr(response_obj, "text", None)
                    if response_text is None:
                        try:
                            response_text = str(response_obj)
                        except Exception:
                            response_text = None
                details = [f"type={type(e).__name__}"]
                if status_code is not None:
                    details.append(f"status_code={status_code}")
                if response_text:
                    details.append(f"response={response_text}")
                return f"API request error: {str(e)} [{' ; '.join(details)}]"

        data = {
            'messages': [
                {'role': 'system', 'content': 'You are a helpful assistant.'},
                {'role': 'user', 'content': input_text}
            ],
            'temperature': temperature,
            'max_tokens': max_tokens
        }

        # OpenRouter需要将model字段放在请求体中
        if "openrouter.ai" in self.url:
            data['model'] = self.model

        if return_json:
            data['response_format'] = {"type": "json_object"}

        try:
            response = requests.post(self.url, headers=self.headers, json=data, verify=False, timeout=60)
            response.raise_for_status()  # 如果HTTP状态码不是2xx，则抛出异常

            response_data = response.json()

            if 'choices' in response_data and len(response_data['choices']) > 0:
                message = response_data['choices'][0].get('message', {})
                if message and 'content' in message:
                    return message['content']

            # 如果不满足上述条件，返回一个表示未知的默认值
            return "I do not know."

        except requests.exceptions.RequestException as e:
            status_code = e.response.status_code if getattr(e, "response", None) is not None else None
            response_text = e.response.text if getattr(e, "response", None) is not None else None
            details = [f"type={type(e).__name__}"]
            if status_code is not None:
                details.append(f"status_code={status_code}")
            if response_text:
                details.append(f"response={response_text}")
            return f"API request error: {str(e)} [{' ; '.join(details)}]"
        except ValueError as e:  # requests.json() a ValueError if the response body does not contain valid json.
            return f"API response JSON parsing error: {str(e)}"
        except Exception as e:
            return f"An unexpected error occurred: {str(e)} [type={type(e).__name__}; traceback={traceback.format_exc(limit=1).strip()}]"
