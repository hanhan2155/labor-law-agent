"""安全打包脚本：生成可提交至超星平台的干净 ZIP 包。

特点：
1. 仅打包 `git ls-files` 追踪的干净源码与文档，天然排除 .env、.venv、*.db、.pytest_cache 等；
2. 内置密钥泄露扫描：若发现疑似真实 API Key（如 sk-ws-...），直接中止打包；
3. 自动提醒文档中是否仍残留“待填：”或“【”占位符。

用法：
    python scripts/pack_submission.py
"""

from __future__ import annotations

import re
import subprocess
import sys
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_ZIP = PROJECT_ROOT / "dist" / "labor-law-agent-submission.zip"

FORBIDDEN_PARTS = {".venv", "venv", ".pytest_cache", "__pycache__", "dist"}
FORBIDDEN_NAMES = {".env"}
FORBIDDEN_SUFFIXES = {".db", ".sqlite", ".sqlite3", ".pyc", ".zip"}

# 匹配真实 sk- 开头长密钥（排除示例 sk-xxx / sk-test / sk-mock）
SECRET_PATTERN = re.compile(r"sk-[A-Za-z0-9_-]{20,}")
SAFE_SECRET_PREFIXES = ("sk-xxx", "sk-test", "sk-mock")


def get_tracked_files() -> list[Path]:
    result = subprocess.run(
        ["git", "ls-files"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    files: list[Path] = []
    for raw in result.stdout.splitlines():
        line = raw.strip()
        if not line:
            continue
        # 处理 git 对中文文件名加引号转义的情况
        if line.startswith('"') and line.endswith('"'):
            line = line[1:-1].encode("latin1").decode("unicode_escape").encode("latin1").decode("utf-8")
        path = PROJECT_ROOT / line
        if path.is_file():
            files.append(path)
    return files


def audit_and_pack() -> int:
    files = get_tracked_files()
    if not files:
        print("错误：未找到任何 Git 追踪文件。", file=sys.stderr)
        return 1

    # 1. 安全红线检查
    leaked_files: list[str] = []
    placeholder_warnings: list[str] = []

    safe_files: list[Path] = []
    for file_path in files:
        rel = file_path.relative_to(PROJECT_ROOT)
        if any(part in FORBIDDEN_PARTS for part in rel.parts):
            continue
        if file_path.name in FORBIDDEN_NAMES or file_path.suffix.lower() in FORBIDDEN_SUFFIXES:
            print(f"[拦截] 敏感或运行期文件不允许进入提交包：{rel}", file=sys.stderr)
            return 2

        text = file_path.read_text(encoding="utf-8", errors="ignore")
        for match in SECRET_PATTERN.findall(text):
            if not any(match.startswith(prefix) for prefix in SAFE_SECRET_PREFIXES):
                leaked_files.append(str(rel))
                break

        if file_path.suffix.lower() == ".md":
            if "待填：" in text or "【" in text:
                placeholder_warnings.append(str(rel))

        safe_files.append(file_path)

    if leaked_files:
        print(f"[中止] 检测到疑似真实 API Key，拒绝打包：{leaked_files}", file=sys.stderr)
        return 3

    # 2. 写入干净 ZIP
    OUTPUT_ZIP.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(OUTPUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in safe_files:
            rel = file_path.relative_to(PROJECT_ROOT)
            zf.write(file_path, arcname=str(Path("labor-law-agent") / rel))

    size_kb = OUTPUT_ZIP.stat().st_size / 1024
    print(f"[成功] 已生成安全提交包：{OUTPUT_ZIP}（共 {len(safe_files)} 个文件，{size_kb:.1f} KB）")
    print("[核验] 已确认排除 .env / .venv / *.db / .pytest_cache，且零真实密钥泄露。")

    if placeholder_warnings:
        print("\n[提醒] 以下文档仍含「待填：」或「【」占位符，正式提交超星前请务必补齐：")
        for item in placeholder_warnings:
            print(f"  - {item}")
    return 0


if __name__ == "__main__":
    raise SystemExit(audit_and_pack())
