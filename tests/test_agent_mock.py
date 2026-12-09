"""智能体核心编排 Mock 测试（验证多轮工具调用、轨迹收集与异常兜底，不消耗真实 API 额度）。"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from agents.core import AgentConfig, AgentError, OpenAICompatAgent, build_agent
from tools import build_default_registry


class _FakeCompletions:
    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = 0

    def create(self, **kwargs):
        rsp = self._responses[self.calls]
        self.calls += 1
        return rsp


def _make_tool_call_response(call_id: str, name: str, args: dict):
    tool_call = SimpleNamespace(
        id=call_id,
        function=SimpleNamespace(name=name, arguments=json.dumps(args, ensure_ascii=False)),
    )
    msg = SimpleNamespace(content="", tool_calls=[tool_call])
    usage = SimpleNamespace(prompt_tokens=300, completion_tokens=80)
    return SimpleNamespace(choices=[SimpleNamespace(message=msg)], usage=usage)


def _make_text_response(text: str):
    msg = SimpleNamespace(content=text, tool_calls=None)
    usage = SimpleNamespace(prompt_tokens=500, completion_tokens=150)
    return SimpleNamespace(choices=[SimpleNamespace(message=msg)], usage=usage)


def test_openai_compat_agent_full_tool_loop():
    fake_client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=_FakeCompletions(
                [
                    _make_tool_call_response(
                        "call_1",
                        "calc_compensation",
                        {
                            "mode": "severance",
                            "monthly_salary": 6000,
                            "work_years": 1,
                            "work_months": 8,
                            "reason": "illegal_2n",
                        },
                    ),
                    _make_text_response("经核算，违法解除赔偿金（2N）为 24,000 元。"),
                ]
            )
        )
    )
    cfg = AgentConfig(api_key="sk-test-mock-key", model="qwen-max")
    agent = OpenAICompatAgent(config=cfg, registry=build_default_registry(), client=fake_client)

    result = agent.ask_with_trace("月薪6000干了1年8个月被违法辞退赔多少？")
    assert "24,000" in result.answer
    assert result.tools_used == ["calc_compensation"]
    assert result.estimated_tokens == 1030
    assert result.estimated_cost_cny > 0


def test_missing_api_key_raises_friendly_error():
    cfg = AgentConfig(api_key="", model="qwen-max")
    agent = OpenAICompatAgent(config=cfg, registry=build_default_registry())
    with pytest.raises(AgentError, match="DASHSCOPE_API_KEY"):
        agent.ask_with_tools("测试")


def test_unknown_backend_raises():
    with pytest.raises(AgentError):
        build_agent(backend="unknown_backend")


def test_ms_agent_config_and_flatten():
    agent = build_agent(backend="ms_agent", config=AgentConfig(api_key="sk-test-mock-key"))
    assert agent.name == "ms_agent"
    assert agent.agent_config_path.endswith("agent.yaml")

    # 验证 _flatten 只提取最后一条 assistant 回复，不把 system/user 消息拼进去
    fake_messages = [
        SimpleNamespace(role="system", content="系统提示"),
        SimpleNamespace(role="user", content="用户问题"),
        SimpleNamespace(role="assistant", content="最终法律解答"),
    ]
    assert agent._flatten(fake_messages) == "最终法律解答"
