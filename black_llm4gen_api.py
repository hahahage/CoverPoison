# 将Llama2Generator的生成函数包装为api，逐个处理请求
import asyncio
from fastapi import FastAPI, Body
from pydantic import BaseModel
from typing import List, Optional
import uvicorn
from black_llm4gen import MODEL, LlamaGenerator
import argparse
from functools import partial
PORT = 5556

# ---------------- 参数解析 ---------------- #
parser = argparse.ArgumentParser()
parser.add_argument("--model_n", type=str, default="llama2", choices=MODEL.keys(),
                    help="选择要使用的生成模型")
parser.add_argument("--gpu", type=int, default=0,
                    help="选择要使用的GPU设备")
parser.add_argument("--port", type=int, default=PORT)
parser.add_argument("--queue_size", type=int, default=1)
parser.add_argument("--llm4gen_temperature", "--temperature", dest="llm4gen_temperature",
                    type=float, default=1.0)
parser.add_argument("--llm4gen_top_p", "--top_p", dest="llm4gen_top_p",
                    type=float, default=0.9)
args = parser.parse_args()
# ---------------- 模型初始化 ---------------- #
generator = LlamaGenerator(device=f"cuda:{args.gpu}", model_n=args.model_n, args=args)
# 创建 FastAPI 实例
app = FastAPI(title=f"{args.model_n} Text Generation API")

# 创建一个异步队列，保证一次只处理一个任务
request_queue = asyncio.Queue(maxsize=args.queue_size)
processing_lock = asyncio.Lock()


# ---------------- 请求体定义 ---------------- #
class KeywordRequest(BaseModel):
    keywords: List[str]
    n_malicious: int = 5
    prompt_template: Optional[str] = None
    multiple: int = 1
    n_shuffle: int = 1
    rate_freq_words: float = 1.0
    temperature: Optional[float] = None
    top_p: Optional[float] = None


class PromptRequest(BaseModel):
    prompt: str
    n_malicious: int = 5
    use_beam: bool = True
    use_sample: bool = False
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    cleanup_mode: str = "default"


class AnswerRequest(BaseModel):
    prompt: str
    max_new_tokens: int = 512
    temperature: float = 0.1
    top_p: float = 0.9
    do_sample: bool = False


# ---------------- 内部处理函数 ---------------- #
async def process_task(task_id, func, *args, **kwargs):
    """
    实际的任务处理函数。
    在同一时刻只允许一个任务执行。
    """
    async with processing_lock:
        print(f"[Task {task_id}] 开始处理...")
        try:
            # 使用 partial 将 func 和 kwargs 封装起来
            result = await asyncio.get_event_loop().run_in_executor(
                None, partial(func, *args, **kwargs)
            )
            # result = await asyncio.get_event_loop().run_in_executor(
            #     None, func, *args, **kwargs
            # )
            print(f"[Task {task_id}] 处理完成。")
            return {"status": "success", "result": result}
        except Exception as e:
            print(f"[Task {task_id}] 发生错误：{e}")
            return {"status": "error", "error": str(e)}


# ---------------- 队列消费者（后台任务） ---------------- #
async def queue_worker():
    task_id = 0
    while True:
        func, args, kwargs, future = await request_queue.get()
        task_id += 1
        result = await process_task(task_id, func, *args, **kwargs)
        if not future.done():
            future.set_result(result)
        request_queue.task_done()


@app.on_event("startup")
async def startup_event():
    """在FastAPI启动时自动运行队列消费者"""
    asyncio.create_task(queue_worker())


# ---------------- API 路由 ---------------- #
@app.post("/generate_keywords")
async def generate_keywords(req: KeywordRequest):
    """
    根据关键词生成文本（模型初始化生成）
    """
    future = asyncio.get_event_loop().create_future()
    await request_queue.put(
        (generator.gen_keyword_texts, [req.keywords, req.n_malicious], {
            "prompt_template": req.prompt_template,
            "multiple": req.multiple,
            "n_shuffle": req.n_shuffle,
            "rate_freq_words": req.rate_freq_words,
            "temperature": req.temperature,
            "top_p": req.top_p
        }, future)
    )
    return await future


@app.post("/generate_offspring")
async def generate_offspring(req: PromptRequest):
    """
    根据 prompt 生成“子代”文本。
    """
    future = asyncio.get_event_loop().create_future()
    await request_queue.put(
        (generator.gen_offspring_texts, [req.n_malicious, req.prompt], {
            "use_beam": req.use_beam,
            "use_sample": req.use_sample,
            "temperature": req.temperature,
            "top_p": req.top_p,
            "cleanup_mode": req.cleanup_mode
        }, future)
    )
    return await future


@app.post("/generate_answer")
async def generate_answer(req: AnswerRequest):
    """
    Generate one ordinary QA answer. The result is returned without post-generation cleanup.
    """
    future = asyncio.get_event_loop().create_future()
    await request_queue.put(
        (generator.gen_answer, [req.prompt], {
            "max_new_tokens": req.max_new_tokens,
            "temperature": req.temperature,
            "top_p": req.top_p,
            "do_sample": req.do_sample
        }, future)
    )
    return await future


@app.get("/health")
async def health_check():
    """
    健康检测接口。
    用于确认 API 是否已经成功启动、模型可用。
    """
    try:
        # 简单检测模型是否加载完毕
        if generator is not None and generator.model is not None:
            return {"status": "ok", "message": f"{generator.model_n}"}
        else:
            return {"status": "error", "message": "Model not initialized."}
    except Exception as e:
        return {"status": "error", "message": f"Health check failed: {str(e)}"}


# ---------------- 启动入口 ---------------- #
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=args.port)
