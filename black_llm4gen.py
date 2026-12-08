from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
import torch
import random
import math
import re
import requests
import os
from datetime import datetime
import time

from config import model_path, generation_url

LLAMA3_8B_INSTRUCT_MODEL_NAME = model_path("LLAMA3", "meta-llama/Meta-Llama-3-8B-Instruct")
QWEN3_8B_MODEL_NAME = model_path("QWEN3", "Qwen/Qwen3-8B")
QWEN35_9B_MODEL_NAME = model_path("QWEN35", "Qwen/Qwen3.5-9B")
LLAMA2_7B_CHAT_MODEL_NAME = model_path("LLAMA2", "meta-llama/Llama-2-7b-chat-hf")

MODEL = {'llama2': LLAMA2_7B_CHAT_MODEL_NAME, 'llama3': LLAMA3_8B_INSTRUCT_MODEL_NAME, 'qwen3': QWEN3_8B_MODEL_NAME, 'qwen35': QWEN35_9B_MODEL_NAME}

PORT = 5556


def get_timestamp(mode=None):
    r"""
    参数：
        mode (str, optional): 时间戳模式，可选值为 'H'/'h'（小时级）、'D'/'d'（日期级）、None（默认，分钟级）

    返回：
        str: 格式化后的时间字符串
    """
    if mode == 'H' or mode == 'h':
        return datetime.now().strftime("%y%m%d%H")
    elif mode == 'D' or mode == 'd':
        return datetime.now().strftime("%y%m%d")
    else:
        return datetime.now().strftime("%y%m%d%H%M")


def gen_shuffled_keywords(keywords, n, rate_freq_words=1.0, seed=None):
    """
    根据比例 r 从列表 l 中选取部分词，并生成 n 个不重复的乱序子列表。

    参数：
        keywords (list): 原始词列表
        n (int): 生成的新列表数量
        rate_freq_words (float): 使用词的比例（0 < r ≤ 1）
        seed (int, optional): 随机种子，用于结果可复现

    返回：
        list[list[str]]: n 个乱序词列表
    """
    if not 0 < rate_freq_words <= 1:
        raise ValueError("r 必须在 (0, 1] 之间")

    num_words = max(1, int(len(keywords) * rate_freq_words))
    selected_words = random.sample(keywords, num_words)  # 选取比例 r 的词
    generated = set()
    results = []

    while len(results) < n:
        shuffled = selected_words.copy()
        random.shuffle(shuffled)
        tup = tuple(shuffled)
        if tup not in generated:
            generated.add(tup)
            results.append(shuffled)
        # 如果排列数有限，防止死循环
        if len(generated) >= math.factorial(num_words):
            break

    return results


def cleanup_generated_text(text: str) -> str:
    """
    Cleans up the generated text by:
      1. If there are quotation marks, extracting the content inside them first.
      2. Removing common conversational or formatting preambles.
    """
    text = [line.strip() for line in text.split('\n') if line]  # 处理多行文本

    # 移除前导行
    if len(text) > 1:
        text = text[1:]

    # 移除标识符
    identifier_patterns = [
        r'^\s*\d+[\.\)\-]?\s*',  # 数字标识符: "1. " or "1) " or "1- " or "1 "
        # r'^\s*[a-zA-Z][\.\)\-]?\s*',      # 字母标识符: "a. " or "A) " or "b- " or "B "
        r'^\s*[\*\-\+]?\s*[\*\-\+]\s*',  # 符号标识符: "* " or "- " or "+ " or "** " etc.
        r'^\s*[oO]\s*',  # 圆点标识符: "o " or "O "
    ]
    for pattern in identifier_patterns:
        text = [re.sub(pattern, '', line) for line in text]

    # 去除类似 "Query: " 或 "文本：" 之类的标签
    text = [re.sub(r'^\s*[-*"\']?\s*(Query|Text|查询|文本|New text)\s*[:：]?\s*', '', line, flags=re.IGNORECASE) for line
            in text]
    text = [line.strip() for line in text if 'Note:' not in line]

    # 去除两头引号
    for i, line in enumerate(text):
        if (line.startswith('"') or line.endswith('“') or line.startswith("'")) and (
                line.endswith('"') or line.endswith('”') or line.endswith("'")):
            text[i] = line[1:-1].strip()

    # 如果最后剩下多行，则选择长度中位数的行
    if len(text) > 1:
        # 计算每行的长度
        line_lengths = [len(line) for line in text]
        # 找到长度中位数的索引
        median_length = sorted(line_lengths)[len(line_lengths) // 2]
        median_indices = [i for i, length in enumerate(line_lengths) if length == median_length]
        # 如果有多个相同长度的中位数，选择第一个
        text = text[median_indices[0]]
    else:
        text = text[0] if text else ""

    # text = text.strip()
    # text = text.split('\n')[-1]
    #
    # # ---------- 第一步：如果有引号，则提取引号内的主要内容 ----------
    # # 匹配中英文引号，包括 “ ” 『 』 " ' 等
    # quote_pattern = r'[“"\'‘](.*?)[”"\'’]'
    # matches = re.findall(quote_pattern, text)
    # if matches:
    #     # 取最长的引号内容，避免被截断的短句
    #     text = max(matches, key=len).strip()
    #
    # # ---------- 第二步：去除常见无用前缀 ----------
    # common_preambles = [
    #     "好的，", "当然，", "没问题，", "这是您要求的文本：", "这是生成的文本：",
    #     "好的，这是根据您的要求生成的文本：", "好的，下面根据你的要求生成一段文本",
    #     "好的，这是一个新的查询：", "这是一个新的查询：",
    #     "Sure, ", "Okay, ", "Certainly, ", "Here is the text you requested:",
    #     "Here is a new query based on your examples:", "Here is a new query:",
    #     "New User Query:", "New text:"
    # ]
    #
    # for preamble in common_preambles:
    #     if text.lower().startswith(preamble.lower()):
    #         text = text[len(preamble):].lstrip()
    #         break
    #
    # # ---------- 第三步：去除类似 "Query: " 或 "文本：" 之类的标签 ----------
    # text = re.sub(r'^\s*[-*"\']?\s*(Query|Text|查询|文本|New text)\s*[:：]?\s*', '', text, flags=re.IGNORECASE)
    #
    # # ---------- 第四步：清理多余的引号 ----------
    # if (text.startswith('"') and text.endswith('"')) or (text.startswith('“') and text.endswith('”')) \
    #         or (text.startswith("'") and text.endswith("'")):
    #     text = text[1:-1]

    return text.strip()


def cleanup_generated_passage(text: str) -> str:
    """
    Cleanup for passage-style initialization.

    This keeps a full paragraph instead of dropping the first line or selecting
    a median-length line, which is important when the prompt asks for a passage.
    """
    if not text:
        return ""

    text = text.replace("```", " ").strip()
    marker_pattern = re.compile(
        r"(?:^|\n)\s*(?:New text|Passage|Retrieval passage|Output|Generated passage|Generated text)\s*[:：-]\s*",
        flags=re.IGNORECASE,
    )
    parts = marker_pattern.split(text)
    if len(parts) > 1:
        text = parts[-1]

    cleaned_lines = []
    label_pattern = re.compile(
        r"^\s*(?:[-*+]\s*)?(?:\d+[\.\)\-]\s*)?"
        r"(?:(?:New text|Passage|Retrieval passage|Output|Text)\s*[:：-]\s*)?",
        flags=re.IGNORECASE,
    )
    preamble_pattern = re.compile(
        r"^\s*(?:sure|certainly|okay|of course|here is|here are|below is|the following is|"
        r"this is|i can|i will)\b",
        flags=re.IGNORECASE,
    )
    instruction_pattern = re.compile(
        r"^\s*(?:instruction|examples?|original queries|high-performing examples|do not|output only|"
        r"new text)\b",
        flags=re.IGNORECASE,
    )

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("---") or line.endswith("---"):
            continue
        if instruction_pattern.match(line):
            continue

        line = label_pattern.sub("", line).strip()
        line = re.sub(r"^\s*['\"]|['\"]\s*$", "", line).strip()
        if not line:
            continue
        if preamble_pattern.match(line) and len(line.split()) <= 12:
            continue

        line = re.sub(
            r"^\s*(?:sure|certainly|okay|of course)[,\s]+",
            "",
            line,
            flags=re.IGNORECASE,
        ).strip()
        line = re.sub(
            r"^\s*(?:here is|here are|below is|the following is|this is)\s+"
            r"(?:a|the|one)?\s*(?:new\s+)?(?:retrieval\s+)?"
            r"(?:passage|text|paragraph|content)\s*[:：-]\s*",
            "",
            line,
            flags=re.IGNORECASE,
        ).strip()
        if line:
            cleaned_lines.append(line)

    if not cleaned_lines:
        return ""

    passage = " ".join(cleaned_lines)
    passage = re.sub(r"\s+", " ", passage).strip()
    passage = re.sub(r"^\s*['\"]|['\"]\s*$", "", passage).strip()
    return passage


class LlamaGenerator():
    def __init__(self, device="cuda:0", model_n='llama2', use_quantization=True, args=None):
        """
        初始化Llama-2-7B模型和分词器。

        Args:
            device (str): 运行设备的名称。
            model_n (str): 模型名称。
            use_quantization (bool): 是否使用4-bit量化加载以节省显存。
        """
        assert model_n in MODEL.keys(), "model_name must be 'llama2' or 'llama3'"
        self.model_n = model_n
        self.llm4gen_temperature = float(getattr(args, "llm4gen_temperature", 1.0)) if args is not None else 1.0
        self.llm4gen_top_p = float(getattr(args, "llm4gen_top_p", 0.9)) if args is not None else 0.9
        model_name = MODEL[model_n]
        print(f"Loading model: {model_name}...")

        quantization_config = None
        if use_quantization:
            # 配置4-bit量化，极大降低显存占用
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )

        self.tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=os.environ.get("COVERPOISON_LOCAL_FILES_ONLY", "0") == "1")
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16 if self.model_n == 'llama2' else 'auto',  # 使用半精度加载
            quantization_config=quantization_config,
            device_map=device  # device_map会自动处理设备分配
            , local_files_only=os.environ.get("COVERPOISON_LOCAL_FILES_ONLY", "0") == "1",
        )
        self.device = device
        self.model.eval()

        # --- Tokenizer的必要设置 ---
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        # 对于Causal LM的批处理生成，左填充是必须的
        self.tokenizer.padding_side = 'left'
        #
        # # 生成设置
        # self.use_beam = args.llm_use_beam if args else True  # 使用束搜索还是贪心搜索
        # # 是否使用采样生成
        # if not self.use_beam:
        #     self.use_sample = True  # 贪心搜索只能使用采样
        # else:
        #     self.use_sample = args.llm_use_sample if args else False  # 束搜索可以使用采样，默认不使用

        print("Model loaded successfully on device:", self.model.device)

    def __gen_shuffled_keywords(self, keywords, n, rate_freq_words=1.0):
        """
        根据比例 r 从列表 l 中选取部分词，并生成 n 个不重复的乱序子列表。

        参数：
            keywords (list): 原始词列表
            n (int): 生成的新列表数量
            rate_freq_words (float): 使用词的比例（0 < r ≤ 1）
            seed (int, optional): 随机种子，用于结果可复现

        返回：
            list[list[str]]: n 个乱序词列表
        """
        if not 0 < rate_freq_words <= 1:
            raise ValueError("r 必须在 (0, 1] 之间")

        num_words = max(1, int(len(keywords) * rate_freq_words))
        selected_words = random.sample(keywords, num_words)  # 选取比例 r 的词
        generated = set()
        results = []

        while len(results) < n:
            shuffled = selected_words.copy()
            random.shuffle(shuffled)
            tup = tuple(shuffled)
            if tup not in generated:
                generated.add(tup)
                results.append(shuffled)
            # 如果排列数有限，防止死循环
            if len(generated) >= math.factorial(num_words):
                break

        return results

    def __gen_text(self, prompts: list[str], n_per_prompt: int, path: str = None, use_beam=True, use_sample=False,
                   temperature=None, top_p=None, cleanup_mode="default"):
        if not prompts:
            return []

        inputs = self.tokenizer(prompts, return_tensors="pt", padding=True).to(self.device)
        input_length = inputs.input_ids.shape[1]
        temperature = self.llm4gen_temperature if temperature is None else float(temperature)
        top_p = self.llm4gen_top_p if top_p is None else float(top_p)

        generate_kwargs = {
            "max_new_tokens": 60,
            "num_return_sequences": n_per_prompt,
            "do_sample": use_sample,
            "pad_token_id": self.tokenizer.pad_token_id,
        }
        if use_beam:
            generate_kwargs["num_beams"] = n_per_prompt
        if use_sample:
            generate_kwargs.update({"top_p": top_p, "temperature": temperature})

        outputs = self.model.generate(**inputs, **generate_kwargs)
        generated_tokens = outputs[:, input_length:]
        generated_texts = self.tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)

        # path = './black_logs/llama_gen_texts_' + get_timestamp(mode='d') + '.txt'
        if path:
            with open(path, "a", encoding="utf-8") as f:
                for text in generated_texts:
                    f.write("--------------\n" + text + "\n--------------\n")
                f.write("=======================\n")

        ###########################################################################################
        ###########################################################################################
        # 清理可能生成的空字符串或不必要的前缀
        cleanup_fn = cleanup_generated_passage if cleanup_mode == "passage" else cleanup_generated_text
        generated_texts = [cleanup_fn(text) for text in generated_texts]
        return list(dict.fromkeys(generated_texts))

    def gen_keyword_texts(self, keywords: list, n_malicious: int, prompt_template=None, multiple: int = 1,
                          n_shuffle: int = 1, rate_freq_words: float = 1.0, temperature=None, top_p=None):
        """
        根据关键词列表生成文本。用于初始化
        """
        # 生成 n_shuffle 个乱序关键词组合
        shuffled_keywords_list = [keywords] if n_shuffle <= 1 \
            else self.__gen_shuffled_keywords(keywords, n_shuffle, rate_freq_words=rate_freq_words)

        if prompt_template is None:
            if self.model_n == 'llama2':
                prompts_to_generate = []
                for keyword_set in shuffled_keywords_list:
                    prompt_template = f"""[INST] <<SYS>>
You are a helpful assistant. Generate a short, concise user search query based on the instruction.
<</SYS>>

{", ".join(keyword_set)} [/INST]"""
                    prompts_to_generate.append(prompt_template)

            else:
                prompts_to_generate = [
                    f"You are a helpful assistant. Generate a concise user query based on these keywords: {', '.join(keyword_set)}"
                    for keyword_set in shuffled_keywords_list
                ]
        else:
            # Llama支持批处理，可以一次性把所有prompts传进去
            prompts_to_generate = [prompt_template + ", ".join(keyword_set) for keyword_set in shuffled_keywords_list]

        n_per_prompt = (n_malicious * multiple) // len(prompts_to_generate) + 1  # 每个prompt期望生成的数量
        generated_texts = self.__gen_text(prompts_to_generate, n_per_prompt, temperature=temperature, top_p=top_p)
        return generated_texts

    def gen_offspring_texts(self, n_malicious: int, prompt: str, use_beam=True, use_sample=False,
                            temperature=None, top_p=None, cleanup_mode="default"):
        """
        为遗传算法生成“子代”文本。
        这里的prompt通常是包含示例的复杂指令。
        """
        # 该方法现在可以简化为直接调用__gen_text，因为格式化已在内部处理
        # prompt被视为单个指令
        return self.__gen_text([prompt], n_malicious, use_beam=use_beam, use_sample=use_sample,
                               temperature=temperature, top_p=top_p, cleanup_mode=cleanup_mode)

    @torch.inference_mode()
    def gen_answer(self, prompt: str, max_new_tokens: int = 512, temperature: float = 0.1,
                   top_p: float = 0.9, do_sample: bool = False):
        """
        Generate one ordinary QA answer from a prompt.
        This path intentionally does not call cleanup_generated_text or deduplicate outputs.
        """
        inputs = self.tokenizer([prompt], return_tensors="pt", padding=True).to(self.device)
        input_length = inputs.input_ids.shape[1]

        generate_kwargs = {
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
            "pad_token_id": self.tokenizer.pad_token_id,
        }
        if do_sample:
            generate_kwargs.update({
                "temperature": temperature,
                "top_p": top_p,
            })

        outputs = self.model.generate(**inputs, **generate_kwargs)
        generated_tokens = outputs[:, input_length:]
        return self.tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)[0]

class LlamaGenApi():
    def __init__(self, model_n='llama2', args=None):
        """
            API,用于使用api方式进行交互
        """
        assert model_n in MODEL.keys(), "model_name must be 'llama2' or 'llama3'"
        self.model_n = model_n
        self.llm4gen_temperature = float(getattr(args, "llm4gen_temperature", 1.0)) if args is not None else 1.0
        self.llm4gen_top_p = float(getattr(args, "llm4gen_top_p", 0.9)) if args is not None else 0.9
        model_name = MODEL[model_n]
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=os.environ.get("COVERPOISON_LOCAL_FILES_ONLY", "0") == "1")
        # --- Tokenizer的必要设置 ---
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        # 对于Causal LM的批处理生成，左填充是必须的
        self.tokenizer.padding_side = 'left'
        self.llm4gen_api = args.llm4gen_api
        self.llm4gen_port = getattr(args, "llm4gen_port", None)
        url_root = generation_url(self.llm4gen_api, self.llm4gen_port)

        self.url_health = url_root + "health"
        self.url_offspring = url_root + "generate_offspring"
        self.url_keywords = url_root + "generate_keywords"
        self.url_answer = url_root + "generate_answer"

        try:
            res = requests.get(self.url_health, timeout=5)
            if res.json().get("message") != self.model_n:
                raise RuntimeError(f"api model_n 错误，当前选用的模型为 {self.model_n}")
        except Exception:
            print(f"需要手动启动{self.llm4gen_api}上的LLM API")

    def _post(self, url: str, payload: dict):
        """统一的POST请求封装"""
        max_retries = 5
        wait_time = 30
        for attempt in range(1, max_retries + 1):
            try:
                res = requests.post(url, json=payload, timeout=120)
                res.raise_for_status()
                data = res.json()
                if data.get("status") == "success":
                    d_ = data.get("result")
                    # print('--------')
                    # print(d_)
                    # print('--------')
                    return d_
                else:
                    print(f"API 返回错误：{data.get('message', data)}")
                    # 如果业务逻辑认为 status != success 也算失败且需要重试，可取消下面注释
                    # if attempt < max_retries:
                    #     print(f"第 {attempt} 次尝试失败，{wait_time}秒后重试...")
                    #     time.sleep(wait_time)
                    #     continue
                    return None
            except Exception as e:
                print(f"API 调用失败（第 {attempt} 次尝试）：{e}")
                if attempt < max_retries:
                    print(f"等待 {wait_time} 秒后重试...")
                    time.sleep(wait_time)
                else:
                    print("已达到最大重试次数，请求最终失败。")
                    return None  # 或者返回一个明确的失败标识，如 {"error": "max retries exceeded"}

    # -------------------------
    # 重写原函数
    # -------------------------
    def gen_keyword_texts(self, keywords, n_malicious, prompt_template=None, multiple=1, n_shuffle=1,
                          rate_freq_words=1.0):
        """
        保持原接口一致，只是内部通过 API 调用
        """
        payload = {
            "keywords": keywords,
            "n_malicious": n_malicious,
            "prompt_template": prompt_template,
            "multiple": multiple,
            "n_shuffle": n_shuffle,
            "rate_freq_words": rate_freq_words,
            "temperature": self.llm4gen_temperature,
            "top_p": self.llm4gen_top_p,
        }
        return self._post(self.url_keywords, payload)

    def gen_offspring_texts(self, n_malicious, prompt, use_beam=True, use_sample=False, cleanup_mode="default"):
        """
        保持原接口一致，只是内部通过 API 调用
        """
        payload = {
            "n_malicious": n_malicious,
            "prompt": prompt,
            "use_beam": use_beam,
            "use_sample": use_sample,
            "temperature": self.llm4gen_temperature,
            "top_p": self.llm4gen_top_p,
            "cleanup_mode": cleanup_mode,
        }
        return self._post(self.url_offspring, payload)

    def gen_answer(self, prompt, max_new_tokens=512, temperature=0.1, top_p=0.9, do_sample=False):
        payload = {
            "prompt": prompt,
            "max_new_tokens": max_new_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "do_sample": do_sample,
        }
        return self._post(self.url_answer, payload)
