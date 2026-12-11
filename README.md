# 职法通（大学生实习与就业劳动法规智能助手）

---

## 一、项目简介

「职法通」是一款面向在校大学生与应届毕业生的劳动法规智能体应用，聚焦实习协议、试用期权益、无故辞退补偿与加班费核算等高频痛点。系统基于课程提供的 ModelScope-Agent 双后端项目骨架开发，接入阿里云百炼 DashScope 大模型与本地 SQLite 法规数据库，通过“法条检索 + 确定性工具计算 + 霸王条款排查 + 维权落地清单”有效抑制大模型编造法条编号和算术出错的问题，并提供脱敏审计日志与成本统计看板。

- **GitHub 代码仓库（Public）**：https://github.com/hanhan2155/labor-law-agent

---

## 二、功能列表

### 必做功能

- [x] **本地 SQLite 劳动法规 RAG 问答**：用户输入试用期、辞退、社保、三方协议或实习权益问题 → 智能体调用 `search_law_kb` 检索本地 SQLite 法规库 → 模型结合真实法条原文生成带明确条号引用的解答；遇到库外问题时主动拒答防幻觉。
- [x] **法定赔偿金与加班费确定性计算**：用户输入月薪、工龄或加班小时数 → 智能体调用 `calc_compensation` 按《劳动合同法》第 47 条 / 第 82 条 / 《劳动法》第 44 条精确核算 N、N+1、2N 赔偿金、加班费或未签合同二倍工资差额。
- [x] **实习协议 / 劳动合同霸王条款体检**：用户粘贴条款或上传 `.txt` 纯文本片段 → 智能体调用 `check_contract_risk` 扫描 SQLite 风险规则表 → 输出风险等级、命中的高危点、法律依据与修改建议。

### 可选 / 加分功能

- [x] **SQLite 问答审计日志与数据统计看板**（结合数据科学与大数据技术专业特色）：每次问答的耗时、调用工具、Token 消耗与估算成本自动写入 SQLite `query_logs` 表，在前端第三标签页实时展示 KPI 卡片、工具调用频次柱状图、脱敏审计日志与法规库分类浏览器。
- [x] **工具调用轨迹与法规依据可视化**：每条回答下方可折叠查看工具入参、原始返回 JSON 与检索命中的法条原文，便于现场答辩展示智能体决策链路。
- [x] **维权行动清单与文书草稿生成（v2.1 第 4 位成员独立模块，负责人：方昊阳）**：新增第 4 个业务工具 `generate_rights_plan`，输入纠纷类型（无故辞退 / 拖欠工资 / 试用期不交社保 / 未签劳动合同 / 加班费 / 实习协议违约 / 押金扣押证件），基于纯本地规则引擎（`data/rights_templates.json` + `tools/rights_toolkit.py`，零 Token、离线可用、平均 0.09 ms）自动输出：
  - **标准化证据清单**：按“劳动关系、工资标准、事实证据、催告记录”分组，标注「必需 / 加分」与取证理由；
  - **维权步骤时间线**：书面协商 → 12333 与劳动监察 → 劳动仲裁 → 诉讼执行，含时间要求、渠道、动作与法条依据；
  - **文书草稿一键下载**：《工资催告函》《劳动仲裁申请书》支持 `.md` / `.txt` 双格式导出（支持填入主张金额与自动补全仲裁机构行政区划），并在「🧭 维权行动落地」标签页支持完整方案下载。

---

## 三、技术栈

| 层次 | 选型 | 版本 | 为什么选它 |
|---|---|---|---|
| 模型 | 阿里云百炼 DashScope（`qwen-max` / `qwen-plus` / `qwen-turbo`） | OpenAI 兼容端点 | 中文法律语义理解与 Function Calling 准确率高，支持按需切换低成本模型 |
| 智能体框架 | ModelScope-Agent（`ms_agent.agent.LLMAgent` + `Config.from_task`）+ `OpenAICompatAgent` 双后端 | `ms-agent>=1.3.0` / `openai>=1.30.0,<3.0.0` | 双后端均已实测跑通，兼顾 ModelScope-Agent 框架规范与多工具 Function Calling 灵活性 |
| 数据库与检索 | SQLite3 + 纯 Python 关键词/2-gram TF-IDF 混合检索 | Python 3.12 内置 `sqlite3` | 零外部数据库进程部署，单文件同时支撑法规库、规则库与调用日志分析 |
| 前端界面 | Streamlit | `streamlit>=1.28.0` | 原生支持对话流、折叠轨迹面板与 `pandas` 图表看板，开发效率高 |
| 测试与工程 | pytest + Git | `pytest>=7.4.0` | 覆盖数据库、检索、工具与 Mock 智能体循环，离线即可秒级验证 |

---

## 四、环境准备与运行

### 4.1 环境要求

| 项目 | 要求 |
|---|---|
| Python | 3.10 及以上（实测环境：Python 3.12.10） |
| 系统 | Windows 10/11、macOS 或 Linux |
| 其他依赖 | 需联网访问阿里云百炼 DashScope API，无需独立 GPU，无需安装外部数据库服务 |

### 4.2 安装

```bash
# 1. 克隆仓库
git clone https://github.com/hanhan2155/labor-law-agent.git
cd labor-law-agent

# 2. 创建并激活虚拟环境
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

# 3. 安装依赖
pip install -r requirements.txt
```

### 4.3 配置

```bash
# 复制环境变量模板为本地 .env
cp .env.example .env
```

编辑 `.env`，将 `DASHSCOPE_API_KEY` 替换为自己的阿里云百炼 API Key：

```env
DASHSCOPE_API_KEY=你的真实百炼API_Key
MODEL_NAME=qwen-max
DASHSCOPE_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
TEMPERATURE=0.2
MAX_TOOL_ROUNDS=5
```

> ⚠️ **切勿把真实 API Key 提交到 Git 仓库**。`.env` 已写入 `.gitignore`，仓库中仅保留不含真值的 `.env.example`。

### 4.4 运行

```bash
streamlit run app.py
```

启动后浏览器会自动打开 `http://localhost:8501`。首次启动时系统会自动创建 `data/labor_law.db` 并导入 32 条劳动法条文与 10 项合同风险规则，无需手工建表。

### 4.5 验证是否跑通

1. **离线自动化测试验证**：运行 `pytest -v`，预期看到全部 24 条用例通过：

```text
============================= test session starts =============================
platform win32 -- Python 3.12.10, pytest-9.2.0 -- .venv\Scripts\python.exe
collecting ... collected 24 items

tests/test_agent_mock.py::test_openai_compat_agent_full_tool_loop PASSED [  4%]
tests/test_agent_mock.py::test_missing_api_key_raises_friendly_error PASSED [  8%]
tests/test_agent_mock.py::test_unknown_backend_raises PASSED             [ 12%]
tests/test_agent_mock.py::test_ms_agent_config_and_flatten PASSED        [ 16%]
tests/test_database.py::test_init_and_seed_idempotent PASSED             [ 20%]
tests/test_database.py::test_category_filter_and_reset PASSED            [ 25%]
tests/test_database.py::test_query_logs_and_stats PASSED                 [ 29%]
tests/test_rights_toolkit.py::test_registry_registers_rights_tool PASSED [ 33%]
tests/test_rights_toolkit.py::test_generate_plan_by_id PASSED            [ 37%]
tests/test_rights_toolkit.py::test_generate_plan_by_alias PASSED         [ 41%]
tests/test_rights_toolkit.py::test_unknown_dispute_raises_with_options PASSED [ 45%]
tests/test_rights_toolkit.py::test_invalid_amount_rejected PASSED        [ 50%]
tests/test_rights_toolkit.py::test_render_document_md_and_txt PASSED     [ 54%]
tests/test_rights_toolkit.py::test_plan_markdown_has_three_sections PASSED [ 58%]
tests/test_rights_toolkit.py::test_to_plain_text_strips_markup PASSED    [ 62%]
tests/test_rights_toolkit.py::test_templates_integrity PASSED            [ 66%]
tests/test_rights_toolkit.py::test_registry_call_returns_json_and_friendly_error PASSED [ 70%]
tests/test_tools.py::test_registry_has_expected_tools PASSED             [ 75%]
tests/test_tools.py::test_search_law_kb_hit_and_miss PASSED              [ 79%]
tests/test_tools.py::test_calc_compensation_severance PASSED             [ 83%]
tests/test_tools.py::test_calc_compensation_overtime_and_double_wage PASSED [ 87%]
tests/test_tools.py::test_calc_compensation_invalid_args PASSED          [ 91%]
tests/test_tools.py::test_check_contract_risk PASSED                     [ 95%]
tests/test_tools.py::test_registry_unknown_tool PASSED                   [100%]

============================= 24 passed in 0.65s ==============================
```

2. **真实 API 端到端验证**：打开 Streamlit 页面点击「💰 违法辞退 2N 赔偿核算」，真实运行输出如下：

```text
tools=['search_law_kb', 'calc_compensation'] | hit_kb=True | latency=9315ms | tokens=3782 | cost=¥0.01148

结论摘要：根据《中华人民共和国劳动合同法》第八十七条，您有权要求公司支付违法解除劳动合同的赔偿金，金额为 24,000 元人民币。
法规依据 / 计算过程：
- 《中华人民共和国劳动合同法》第八十七条（违法解除按第 47 条标准的二倍即 2N 支付赔偿金）
- 计算过程：2N × 月薪 = 2 × 2.0 × 6000.00 = 24000.00 元
```

---

## 五、目录结构

```text
labor-law-agent/
├── app.py                      # Streamlit 主界面（问答体检页 + 维权落地页 + SQLite 统计看板页）
├── agents/                     # 智能体编排与提示词
│   ├── __init__.py
│   ├── core.py                 # 双后端核心（OpenAICompatAgent / MsAgentAgent）、轨迹与成本估算
│   ├── prompts.py              # 防幻觉系统提示词模板
│   └── agent.yaml              # ModelScope-Agent (ms_agent) 配置文件
├── db/                         # 本地 SQLite 数据库管理层
│   ├── __init__.py
│   └── database.py             # 建表、种子数据导入、脱敏日志写入与统计聚合
├── data/                       # 种子语料（运行后自动生成 labor_law.db，已 gitignore）
│   ├── laws.json               # 32 条高频劳动法与实习就业真实法条
│   ├── contract_rules.json     # 10 项常见霸王条款风险规则
│   └── rights_templates.json   # 7 类劳动纠纷的维权证据/时间线模板 + 3 份文书草稿模板（v2.1 新增）
├── tools/                      # 业务工具与检索层
│   ├── __init__.py             # Tool / ToolRegistry 与默认工具注册（4 个业务工具）
│   ├── rag.py                  # 轻量关键词 + 字符 2-gram TF-IDF 混合检索器
│   ├── labor_tools.py          # search_law_kb / calc_compensation / check_contract_risk
│   └── rights_toolkit.py       # generate_rights_plan：维权清单、证据清单、时间线与文书渲染（v2.1 新增）
├── tests/                      # 自动化单元测试套件
│   ├── test_database.py
│   ├── test_tools.py
│   ├── test_agent_mock.py
│   └── test_rights_toolkit.py  # 维权模块用例（7 类纠纷匹配、文书渲染、模板完整性，v2.1 新增）
├── scripts/                    # 工程辅助脚本
│   └── pack_submission.py      # 安全打包脚本（仅打包 Git 追踪文件，拦截密钥泄露）
├── docs/                       # 课程规范文档
│   ├── 立项提案.md
│   ├── 架构设计.md
│   ├── AI协作披露.md
│   └── 演示答辩大纲.md
├── .env.example                # 环境变量配置模板（不含真实密钥）
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 六、使用指南

### 6.1 怎么用

1. 启动 `streamlit run app.py` 后，确认左侧边栏显示「DASHSCOPE_API_KEY 已就绪」。
2. 在「💬 法规问答与合同体检」标签页中，可直接点击顶部的 5 个快捷场景按钮体验核心闭环，或在底部输入框输入自己的劳动法问题、薪资与工龄。
3. 如需审查实习协议或劳动合同，可直接粘贴条款文本，或展开「上传纯文本合同片段（.txt）」一键体检。
4. 每次回答下方可展开「🔍 查看工具调用轨迹」与「📎 本次检索命中的法规依据」核验真实出处。
5. 切换至「🧭 维权行动落地」标签页：选择纠纷类型、填写姓名/单位/月薪/日期（均可留空），点击「生成维权行动清单」，即可查看证据清单、维权时间线与核心法条，并通过按钮下载《工资催告函》《劳动仲裁申请书》的 `.md` / `.txt` 草稿。**该页完全离线运行，不消耗 API 额度，适合答辩时稳定演示。**
6. 切换至「📊 数据库与调用分析看板」标签页，可查看累计调用次数、平均耗时、估算成本、工具调用频次分布（含 `generate_rights_plan`）以及按分类浏览 SQLite 法规库。

### 6.2 输入输出示例

| 输入 | 输出 | 备注 |
|---|---|---|
| 签了两年合同，试用期两个月，干了一个月主管口头辞退我不给补偿，合法吗？ | 调用 `search_law_kb`，引用《劳动合同法》第 21 条、第 39 条、第 87 条，指出试用期无正当理由辞退违法且需说明理由 | 实测耗时约 11.8s，费用约 ¥0.011 |
| 月薪 6000，干了 1 年 8 个月被无故辞退，能赔多少？ | 联合调用 `search_law_kb` + `calc_compensation`，工龄折算 N=2，违法解除 2N = 24,000 元，附第 47 条与第 87 条出处 | 实测耗时约 9.3s，费用约 ¥0.011 |
| 粘贴含“试用期不交社保、离职扣半个月工资、扣押身份证、放弃加班费”的协议 | 调用 `check_contract_risk`，检出全部 5 项高风险条款，逐条列出对应法规与修改建议 | 实测耗时约 14.9s，费用约 ¥0.013 |
| 《海洋环境保护法》第 88 条深海采矿罚款上限是多少？ | 检索 `hit=False`，明确告知超出本地劳动法规库范围，拒绝编造并建议查阅官方文本 | 实测耗时约 3.7s，防幻觉验证 |
| 我月薪 6000，2024 年 8 月入职，2026 年 10 月被无故辞退，只有口头通知，怎么维权？ | 联合调用 `search_law_kb` + `calc_compensation` + `generate_rights_plan`，算出赔偿金并输出 5 组 23 项证据清单、6 步时间线与催告函/仲裁申请书草稿 | 独立维权页规则引擎耗时约 0.09ms，零 API 成本 |
| 公司拖欠我三个月工资，一直说下个月发 | 调用 `generate_rights_plan`，生成欠薪类证据清单、6 步时间线，含「支付令」路径与加付赔偿金提示 | 支持 `.md` / `.txt` 一键导出 |
| 入职时交了 2000 元押金还扣押了身份证 | 调用 `generate_rights_plan`，列出押金收据与证件交接取证要点、劳动监察与报警路径，提示第 84 条 500–2000 元处罚标准 | 覆盖学生高频入职陷阱 |

### 6.3 已知限制

1. **知识库覆盖范围有限**：当前收录 32 条高频劳动法与高校实习条款，未涵盖各省市地方性最低工资标准与裁审差异。
2. **仅支持纯文本合同体检**：暂不支持扫描件 PDF 或图片的 OCR 识别，单次输入长度限制在 2000 字以内。
3. **轻量词项检索局限**：当前采用 SQLite + 关键词/2-gram TF-IDF 混合打分，适合中小规模精准法规库；若语料扩展到数万条，需升级为稠密向量检索。
4. **单机本地运行**：会话历史保存在内存 `st.session_state` 中，未做多用户账号隔离。
5. **维权模板为全国通用口径**：`data/rights_templates.json` 按《劳动法》《劳动合同法》《社会保险法》《劳动争议调解仲裁法》等全国性规定整理，未细分各省市最低工资标准、社保缴费基数与地方仲裁立案材料差异；文书草稿中的当事人信息、金额与事实经过仍需用户核对后手工补填，暂不支持 Word/PDF 导出。

---

## 七、二次开发指南

### 7.1 怎么加一个新功能

- **新增业务工具**：在 `tools/labor_tools.py` 中编写函数 `def my_tool(args: Dict[str, Any]) -> Dict[str, Any]:`，随后在 `tools/__init__.py` 的 `build_default_registry()` 中调用 `registry.register(...)` 注册 Schema 即可被智能体自动发现。
- **扩充法规或合同规则**：直接在 `data/laws.json` 或 `data/contract_rules.json` 中追加 JSON 条目，进入前端看板页点击「🔄 从 JSON 重建知识库」即可幂等生效。
- **新增一类维权纠纷模板**：在 `data/rights_templates.json` 的 `disputes` 数组追加一个对象（需含 `id`、`name`、`aliases`、`claims`、`evidence`、`timeline`、`key_laws`、`tips`、`documents`），前端下拉框与 `generate_rights_plan` 会自动识别，无需改动代码；新增文书模板则在同一文件的 `documents` 中增加键值，并在纠纷的 `documents` 数组里引用。

### 7.2 关键配置项

| 配置项 | 说明 | 默认值 |
|---|---|---|
| `DASHSCOPE_API_KEY` | 阿里云百炼 API Key（必填，存于 `.env`） | 无（必须配置） |
| `MODEL_NAME` | 默认推理模型，可选 `qwen-max` / `qwen-plus` / `qwen-turbo` | `qwen-max` |
| `DASHSCOPE_BASE_URL` | DashScope OpenAI 兼容端点地址 | `https://dashscope.aliyuncs.com/compatible-mode/v1` |
| `TEMPERATURE` | 模型生成温度，越低越严谨 | `0.2` |
| `MAX_TOOL_ROUNDS` | 单次问答最大工具调用轮数，防止死循环 | `5` |
| `SQLITE_DB_PATH` | 自定义 SQLite 数据库文件路径（留空用默认路径） | `data/labor_law.db` |
| `MS_AGENT_CONFIG` | ModelScope-Agent YAML 配置文件路径 | `./agents/agent.yaml` |

### 7.3 依赖说明

- **全部核心依赖**（均在 `requirements.txt` 中自动安装）：`ms-agent>=1.3.0`、`openai>=1.30.0,<3.0.0`（锁定 `<3.0.0` 以避免 `openai 3.x` 的 `httpx2.Timeout` 与 `ms-agent 1.7.0` 冲突）、`dashscope`、`streamlit`、`pandas`、`numpy`、`requests`、`python-dotenv`、`pytest`。
- **安全打包提交**：请使用内置打包脚本生成超星提交 ZIP，切勿直接右键压缩整个目录（以免误带 `.env` 密钥与 `.venv`）：
  ```bash
  python scripts/pack_submission.py
  ```

---

## 八、测试

自动化测试套件位于 `tests/`，全程使用临时 SQLite 数据库与 Mock 模型客户端，**无需消耗真实 API 额度**即可一键运行：

```bash
pytest -v
```

覆盖范围：
- `tests/test_database.py`：SQLite 自动建表、幂等导入、分类筛选、日志写入与聚合统计；
- `tests/test_tools.py`：法规库命中与库外拒答、N/N+1/2N/加班费/双倍工资计算、非法负数拦截、霸王条款扫描；
- `tests/test_rights_toolkit.py`：第 4 个工具注册与 Schema、7 类纠纷的 id/口语别名匹配、证据与时间线输出、文书 `.md`/`.txt` 渲染与占位符填充、模板库完整性校验、非法金额拦截与未知纠纷友好报错；
- `tests/test_agent_mock.py`：多轮 Function Calling 工具循环、`MsAgentAgent` 配置加载与回复抽取、缺 Key 友好提示与非法后端拦截。

### 模块责任人 ↔ 对应 Git Commit 映射表

| 成员 | 负责模块 | 对应核心文件 | 对应提交记录（Commit Hash） |
|---|---|---|---|
| 郭宇涵（组长，202408384209） | 智能体双后端、提示词与架构设计 | `agents/`、`docs/立项提案.md`、`docs/架构设计.md` | `0eb2ecb`、`73341a3`、`a39adb6`、`477f375`、`2933b3c` |
| 张呈博（202408384242） | SQLite 法规库、业务工具层与单元测试 | `db/`、`data/`、`tools/`、`tests/` | `503d931`、`6594d5d`、`dc44cd3`、`551952b`、`63c96a2`（账号 `zcb7821` 复核提交） |
| 饶天宇（202408384231） | Streamlit 前端、数据看板与答辩文档 | `app.py`、`README.md`、`docs/AI协作披露.md`、`docs/演示答辩大纲.md` | `59d1c06`、`35f99b4`、`8635fcd`（账号 `hsfsdlfs` 复核提交） |
| 方昊阳（202408384206） | 维权行动清单与文书草稿生成模块（第 4 个业务工具） | `data/rights_templates.json`、`tools/rights_toolkit.py`、`tests/test_rights_toolkit.py`、`app.py`（维权标签页与下载导出）、`tools/__init__.py`（工具注册） | `7e62a41`、`2875ec1`、`f5b1c02`、`f34aadd`、`2d57626`、`ee5301c`（账号 `方昊阳` 提交） |

---

## 九、AI 协作披露（摘要）

本项目在开发过程中使用 Antigravity 与通义千问辅助完成代码骨架扩展、语料整理、测试用例编写与排错讨论，AI 初始生成代码约占总代码量的 64%，其余约 36% 为团队成员人工编写、重构与调优（包括修复 Windows 下 SQLite 连接未显式 `close()` 导致的 `WinError 32` 文件锁异常、调优检索拒答阈值至 `0.22` 以避免库外误召回、逐条核对 7 类纠纷的证据清单与文书模板法条、以及拦截 `.env.example` 误填密钥风险）。所有 AI 辅助生成的提交已在 Git 记录中标注 `AI:` 前缀。

完整协作过程、代表性 Prompt 案例与成员签字确认请见 [docs/AI协作披露.md](docs/AI协作披露.md)。

---

## 十、参考与致谢

| 来源 | 用途 | 许可证 / 出处 |
|---|---|---|
| 课程《大模型应用开发》期末大作业项目骨架与版型包 | 双后端智能体接口基类、Streamlit 最小骨架与文档版型 | 课程教学提供 |
| ModelScope-Agent（MS-Agent） | 智能体框架接入规范与 YAML 配置参考 | Apache-2.0（ModelScope 开源） |
| 阿里云百炼 DashScope API | 大模型推理与 Function Calling 兼容端点 | 阿里云官方文档 |
| 《中华人民共和国劳动法》《劳动合同法》等公开法规 | 本地知识库种子语料编写依据 | 国家公开法律法规文本 |

---

**项目成员**：郭宇涵（202408384209，组长）、张呈博（202408384242）、饶天宇（202408384231）、方昊阳（202408384206）  
**版本**：v2.1（新增维权行动清单与文书草稿生成模块） **更新日期**：2026-12-11
