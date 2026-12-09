"""职法通 · 智能体核心编排模块。

在课程项目骨架的双后端设计基础上平滑扩展：
- OpenAICompatAgent：基于 DashScope OpenAI 兼容端点 + 自管 Function Calling 循环，
  支持多轮精简上下文、1 次容错重试、完整工具调用轨迹记录与 Token/成本估算。
- MsAgentAgent：基于 ModelScope-Agent（ms_agent.LLMAgent）与 YAML 配置驱动。

两者实现统一的 BaseAgent 接口，上层业务与前端零耦合切换。
"""

from __future__ import annotations

import json
import os
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

try:
    from agents.prompts import DEFAULT_SYSTEM_PROMPT
    from tools import ToolRegistry, build_default_registry
except ImportError:  # pragma: no cover
    import sys

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from agents.prompts import DEFAULT_SYSTEM_PROMPT
    from tools import ToolRegistry, build_default_registry

DEFAULT_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"

# 阿里云百炼公开参考单价（元 / 千 Token，仅用于项目成本估算）
MODEL_PRICE_PER_1K_CNY: Dict[str, tuple[float, float]] = {
    "qwen-max": (0.0024, 0.0096),
    "qwen-plus": (0.0008, 0.0020),
    "qwen-turbo": (0.0003, 0.0006),
}


def load_dotenv() -> None:
    """极简 .env 加载（避免强依赖 python-dotenv）。"""
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env")
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            os.environ.setdefault(key, value)


def estimate_cost_cny(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    """根据模型参考单价估算单次调用人民币成本。"""
    key = (model or "qwen-max").strip().lower()
    in_price, out_price = MODEL_PRICE_PER_1K_CNY.get(key, (0.0024, 0.0096))
    cost = (prompt_tokens / 1000.0) * in_price + (completion_tokens / 1000.0) * out_price
    return round(cost, 6)


@dataclass
class AgentConfig:
    """智能体配置，全部来自环境变量，禁止硬编码密钥。"""

    model: str = field(default_factory=lambda: os.getenv("MODEL_NAME", "qwen-max"))
    api_key: str = field(default_factory=lambda: os.getenv("DASHSCOPE_API_KEY", ""))
    base_url: str = field(
        default_factory=lambda: os.getenv("DASHSCOPE_BASE_URL", DEFAULT_BASE_URL)
    )
    temperature: float = field(
        default_factory=lambda: float(os.getenv("TEMPERATURE", "0.2"))
    )
    max_tool_rounds: int = field(
        default_factory=lambda: int(os.getenv("MAX_TOOL_ROUNDS", "5"))
    )
    max_history_turns: int = 4
    system_prompt: str = field(
        default_factory=lambda: os.getenv("SYSTEM_PROMPT") or DEFAULT_SYSTEM_PROMPT
    )

    def missing_key(self) -> bool:
        key = (self.api_key or "").strip()
        return (not key) or key.startswith("在这里填") or key.startswith("sk-xxx")


@dataclass
class ToolTrace:
    """单次工具调用轨迹记录，用于前端折叠展示与答辩演示。"""

    tool_name: str
    arguments: Dict[str, Any]
    result_preview: str
    parsed_result: Optional[Dict[str, Any]] = None


@dataclass
class AgentResult:
    """智能体完整响应封装。"""

    answer: str
    tool_traces: List[ToolTrace] = field(default_factory=list)
    latency_ms: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    estimated_tokens: int = 0
    estimated_cost_cny: float = 0.0
    hit_kb: bool = False
    backend: str = "openai_compat"
    model: str = "qwen-max"

    @property
    def tools_used(self) -> List[str]:
        return [trace.tool_name for trace in self.tool_traces]

    @property
    def cited_laws(self) -> List[Dict[str, Any]]:
        """提取本次调用中检索工具命中的所有法条。"""
        laws: List[Dict[str, Any]] = []
        seen = set()
        for trace in self.tool_traces:
            if trace.tool_name == "search_law_kb" and isinstance(trace.parsed_result, dict):
                for item in trace.parsed_result.get("matches", []):
                    key = (item.get("law_name"), item.get("article_no"))
                    if key not in seen:
                        seen.add(key)
                        laws.append(item)
        return laws


class AgentError(RuntimeError):
    """智能体运行期错误（缺 Key、接口失败、工具异常）。"""


class BaseAgent(ABC):
    """智能体统一接口。"""

    name: str = "base"

    @abstractmethod
    def chat(self, message: str, history: Optional[List[Dict[str, str]]] = None) -> str:
        """单轮/多轮纯对话，返回最终文本。"""

    @abstractmethod
    def ask_with_tools(self, message: str) -> str:
        """带工具调用的一次完整问答（兼容原始骨架接口）。"""

    @abstractmethod
    def ask_with_trace(
        self,
        message: str,
        history: Optional[List[Dict[str, str]]] = None,
    ) -> AgentResult:
        """带工具调用与完整可观测轨迹的问答接口。"""

    @abstractmethod
    def available_tools(self) -> List[str]:
        """返回可用工具名列表。"""


class OpenAICompatAgent(BaseAgent):
    """基于 DashScope OpenAI 兼容端点 + 自管 Function Calling 循环。"""

    name = "openai_compat"

    def __init__(
        self,
        config: Optional[AgentConfig] = None,
        registry: Optional[ToolRegistry] = None,
        client: Any = None,
    ) -> None:
        load_dotenv()
        self.config = config or AgentConfig()
        self.registry = registry or build_default_registry()
        self._client = client

    def _get_client(self):
        if self._client is None:
            if self.config.missing_key():
                raise AgentError(
                    "缺少有效的 DASHSCOPE_API_KEY。请复制 .env.example 为 .env 并填入阿里云百炼 API Key。"
                )
            try:
                from openai import OpenAI
            except ImportError as exc:
                raise AgentError("缺少依赖 openai，请执行 pip install -r requirements.txt") from exc
            self._client = OpenAI(
                api_key=self.config.api_key,
                base_url=self.config.base_url,
                timeout=45.0,
            )
        return self._client

    def available_tools(self) -> List[str]:
        return self.registry.names()

    def _tool_schemas(self) -> List[Dict[str, Any]]:
        return [tool.to_schema() for tool in self.registry.all()]

    def _trim_history(self, history: Optional[List[Dict[str, str]]]) -> List[Dict[str, str]]:
        if not history:
            return []
        max_msgs = self.config.max_history_turns * 2
        trimmed = history[-max_msgs:]
        return [
            {"role": item["role"], "content": str(item.get("content", ""))}
            for item in trimmed
            if item.get("role") in ("user", "assistant")
        ]

    def _call_llm_with_retry(self, client: Any, **kwargs: Any) -> Any:
        last_exc: Optional[Exception] = None
        for attempt in range(2):
            try:
                return client.chat.completions.create(**kwargs)
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                if attempt == 0:
                    time.sleep(1.0)
        raise AgentError(f"模型接口调用失败（已重试 1 次）：{last_exc}") from last_exc

    def ask_with_trace(
        self,
        message: str,
        history: Optional[List[Dict[str, str]]] = None,
    ) -> AgentResult:
        start_ts = time.perf_counter()
        client = self._get_client()
        tools = self._tool_schemas()

        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": self.config.system_prompt},
        ]
        messages.extend(self._trim_history(history))
        messages.append({"role": "user", "content": message})

        traces: List[ToolTrace] = []
        total_prompt_tokens = 0
        total_completion_tokens = 0
        hit_kb = False

        for _ in range(self.config.max_tool_rounds):
            rsp = self._call_llm_with_retry(
                client,
                model=self.config.model,
                messages=messages,
                tools=tools if tools else None,
                temperature=self.config.temperature,
            )

            usage = getattr(rsp, "usage", None)
            if usage is not None:
                total_prompt_tokens += int(getattr(usage, "prompt_tokens", 0) or 0)
                total_completion_tokens += int(getattr(usage, "completion_tokens", 0) or 0)

            choice = rsp.choices[0].message
            calls = getattr(choice, "tool_calls", None)
            if not calls:
                answer = choice.content or ""
                latency_ms = int((time.perf_counter() - start_ts) * 1000)
                if total_prompt_tokens == 0 and total_completion_tokens == 0:
                    total_prompt_tokens = max(100, len(str(messages)) // 2)
                    total_completion_tokens = max(50, len(answer) // 2)
                total_tokens = total_prompt_tokens + total_completion_tokens
                return AgentResult(
                    answer=answer,
                    tool_traces=traces,
                    latency_ms=latency_ms,
                    prompt_tokens=total_prompt_tokens,
                    completion_tokens=total_completion_tokens,
                    estimated_tokens=total_tokens,
                    estimated_cost_cny=estimate_cost_cny(
                        self.config.model, total_prompt_tokens, total_completion_tokens
                    ),
                    hit_kb=hit_kb,
                    backend=self.name,
                    model=self.config.model,
                )

            messages.append(
                {
                    "role": "assistant",
                    "content": choice.content or "",
                    "tool_calls": [
                        {
                            "id": call.id,
                            "type": "function",
                            "function": {
                                "name": call.function.name,
                                "arguments": call.function.arguments,
                            },
                        }
                        for call in calls
                    ],
                }
            )

            for call in calls:
                name = call.function.name
                try:
                    args = json.loads(call.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = {}

                raw_result = self.registry.call(name, args)
                parsed: Optional[Dict[str, Any]] = None
                try:
                    maybe = json.loads(raw_result)
                    if isinstance(maybe, dict):
                        parsed = maybe
                        if name == "search_law_kb" and maybe.get("hit") is True:
                            hit_kb = True
                except json.JSONDecodeError:
                    pass

                traces.append(
                    ToolTrace(
                        tool_name=name,
                        arguments=args,
                        result_preview=raw_result[:600],
                        parsed_result=parsed,
                    )
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "name": name,
                        "content": raw_result,
                    }
                )

        latency_ms = int((time.perf_counter() - start_ts) * 1000)
        return AgentResult(
            answer="（已达到最大工具调用轮数，请提高 MAX_TOOL_ROUNDS 或缩小问题范围。）",
            tool_traces=traces,
            latency_ms=latency_ms,
            prompt_tokens=total_prompt_tokens,
            completion_tokens=total_completion_tokens,
            estimated_tokens=total_prompt_tokens + total_completion_tokens,
            estimated_cost_cny=estimate_cost_cny(
                self.config.model, total_prompt_tokens, total_completion_tokens
            ),
            hit_kb=hit_kb,
            backend=self.name,
            model=self.config.model,
        )

    def ask_with_tools(self, message: str) -> str:
        return self.ask_with_trace(message).answer

    def chat(self, message: str, history: Optional[List[Dict[str, str]]] = None) -> str:
        client = self._get_client()
        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": self.config.system_prompt},
        ]
        messages.extend(self._trim_history(history))
        messages.append({"role": "user", "content": message})
        rsp = self._call_llm_with_retry(
            client,
            model=self.config.model,
            messages=messages,
            temperature=self.config.temperature,
        )
        return rsp.choices[0].message.content or ""


class MsAgentAgent(BaseAgent):
    """基于 ModelScope-Agent（ms_agent.LLMAgent）的实现。"""

    name = "ms_agent"

    def __init__(
        self,
        config: Optional[AgentConfig] = None,
        registry: Optional[ToolRegistry] = None,
        agent_config_path: Optional[str] = None,
    ) -> None:
        load_dotenv()
        self.config = config or AgentConfig()
        self.registry = registry or build_default_registry()
        default_yaml = os.path.join(os.path.dirname(os.path.abspath(__file__)), "agent.yaml")
        self.agent_config_path = (
            agent_config_path or os.getenv("MS_AGENT_CONFIG") or default_yaml
        )
        self._agent = None

    def _get_agent(self):
        if self._agent is None:
            if self.config.missing_key():
                raise AgentError(
                    "缺少有效的 DASHSCOPE_API_KEY。请先在 .env 文件中填入阿里云百炼 API Key。"
                )
            try:
                from ms_agent.agent import LLMAgent
                from ms_agent.config import Config
            except ImportError as exc:
                raise AgentError(
                    "当前环境未安装 ms-agent。请执行 pip install -r requirements.txt，"
                    "或在左侧边栏切换到 openai_compat 后端。"
                ) from exc

            if not self.agent_config_path or not os.path.exists(self.agent_config_path):
                raise AgentError(f"未找到 MS-Agent 配置文件：{self.agent_config_path}")

            # 官方规范：通过 Config.from_task 加载 DictConfig，再运行期注入脱敏环境变量
            ms_cfg = Config.from_task(self.agent_config_path)
            ms_cfg.llm.model = self.config.model
            ms_cfg.llm.openai_base_url = self.config.base_url
            ms_cfg.llm.openai_api_key = self.config.api_key
            if hasattr(ms_cfg, "generation_config") and ms_cfg.generation_config is not None:
                ms_cfg.generation_config.temperature = self.config.temperature
            ms_cfg.max_chat_round = self.config.max_tool_rounds
            self._agent = LLMAgent(config=ms_cfg, tag="labor-law-agent")
        return self._agent

    def available_tools(self) -> List[str]:
        return self.registry.names()

    def _flatten(self, result: Any) -> str:
        """从 MS-Agent 返回的消息列表中提取最终 assistant 回复。"""
        if result is None:
            return ""
        if isinstance(result, str):
            return result
        assistant_chunks: List[str] = []
        fallback_chunks: List[str] = []
        try:
            for message in result:
                role = getattr(message, "role", None)
                content = getattr(message, "content", None)
                if isinstance(message, dict):
                    role = message.get("role", role)
                    content = message.get("content", content)
                if content:
                    text = str(content).strip()
                    if role == "assistant":
                        assistant_chunks.append(text)
                    else:
                        fallback_chunks.append(text)
        except TypeError:
            return str(result)
        if assistant_chunks:
            return assistant_chunks[-1]
        return "\n".join(fallback_chunks) if fallback_chunks else str(result)

    def ask_with_trace(
        self,
        message: str,
        history: Optional[List[Dict[str, str]]] = None,
    ) -> AgentResult:
        start_ts = time.perf_counter()
        agent = self._get_agent()
        # 先做一次本地知识库预检索，确保 MS-Agent 后端同样具备法条依据可观测性
        kb_raw = self.registry.call("search_law_kb", {"query": message, "top_k": 3})
        kb_parsed = json.loads(kb_raw)
        hit_kb = bool(kb_parsed.get("hit"))
        enriched_prompt = (
            f"用户问题：{message}\n\n"
            f"本地法规库预检索结果（仅供参考，若未命中请如实拒答）：\n{kb_raw}"
        )
        try:
            import asyncio

            raw_output = asyncio.run(agent.run(enriched_prompt))
        except RuntimeError:
            import asyncio

            raw_output = asyncio.get_event_loop().run_until_complete(agent.run(enriched_prompt))

        answer = self._flatten(raw_output)
        latency_ms = int((time.perf_counter() - start_ts) * 1000)
        est_in = max(120, len(enriched_prompt) // 2)
        est_out = max(60, len(answer) // 2)
        return AgentResult(
            answer=answer,
            tool_traces=[
                ToolTrace(
                    tool_name="search_law_kb",
                    arguments={"query": message, "top_k": 3},
                    result_preview=kb_raw[:600],
                    parsed_result=kb_parsed,
                )
            ],
            latency_ms=latency_ms,
            prompt_tokens=est_in,
            completion_tokens=est_out,
            estimated_tokens=est_in + est_out,
            estimated_cost_cny=estimate_cost_cny(self.config.model, est_in, est_out),
            hit_kb=hit_kb,
            backend=self.name,
            model=self.config.model,
        )

    def ask_with_tools(self, message: str) -> str:
        return self.ask_with_trace(message).answer

    def chat(self, message: str, history: Optional[List[Dict[str, str]]] = None) -> str:
        return self.ask_with_tools(message)


def build_agent(
    backend: str = "openai_compat",
    config: Optional[AgentConfig] = None,
    registry: Optional[ToolRegistry] = None,
) -> BaseAgent:
    """工厂函数：按名称构造智能体实例。"""
    backend = (backend or "openai_compat").strip().lower()
    if backend in ("openai_compat", "openai", "compat"):
        return OpenAICompatAgent(config=config, registry=registry)
    if backend in ("ms_agent", "modelscope", "msagent"):
        return MsAgentAgent(config=config, registry=registry)
    raise AgentError(f"未知 backend：{backend}（可选 openai_compat / ms_agent）")
