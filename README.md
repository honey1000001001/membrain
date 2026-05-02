# MemBrain

> **Associative Memory Engine for AI Agents**
> 为 AI Agent 构建类人脑的长期记忆系统

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)

---

## 为什么需要 MemBrain？

当前 AI Agent 的记忆系统存在根本性缺陷：

| 缺陷 | 说明 |
|------|------|
| **无关联性** | 记忆之间相互孤立，无法通过一个线索联想到相关记忆 |
| **无遗忘机制** | 记忆无限堆积，重要记忆和琐碎信息同等对待 |
| **单模态** | 仅支持文本，无法处理图片、音频、视频 |
| **无情绪感知** | 无法区分情感深刻的记忆和日常琐事 |
| **厂商绑定** | 深度依赖特定 LLM 厂商 API |

MemBrain 从人脑记忆机制中获取灵感，将海马体特征绑定、杏仁核情绪编码、睡眠巩固、遗忘曲线等生物学机制工程化。

## 核心特性

- **关联记忆** — 多维线索实现跨记忆的联想检索（"闻到咖啡味 → 想起咖啡馆的对话"）
- **三通道检索** — 语义 + 线索 + 情绪，并行检索 + 激活扩散 + 融合排序
- **多模态** — 支持文本、图片、音频、视频的记忆编码与跨模态检索
- **情绪感知** — 情绪强烈的记忆优先编码、衰减更慢
- **遗忘机制** — 模拟人脑遗忘曲线，自动衰减不重要的记忆
- **厂商无关** — LLM 后端可配置，支持本地模型或任意 API 服务
- **边缘友好** — 可在消费级硬件上运行，不强制依赖 GPU

## 快速开始

### Docker Compose 一键部署

```bash
cp .env.example .env
# 编辑 .env 设置 LLM 和数据库密码

docker compose up -d
curl http://localhost:8000/api/v1/health
```

### 使用 Python SDK

```python
from membrain_sdk import MemBrainClient

client = MemBrainClient("http://localhost:8000")

# 存储记忆
await client.remember(text="今天下雨了，一个人在咖啡馆想起大学时光")

# 检索记忆
memories = await client.recall(query="看到一张下雨的照片", top_k=3)
for mem in memories:
    print(f"[{mem.final_score:.2f}] {mem.memory.summary}")

# 联想检索
chain = await client.associate("咖啡味道")
```

### 使用 CLI

```bash
pip install membrain[cli]

membrain service up
membrain memory add "今天下雨了，在咖啡馆想起大学时光"
membrain memory search "下雨天"
membrain memory associate "咖啡味道"
```

## 架构

```
┌─────────────────────────────────────────────┐
│  AI Agent / SDK / CLI / REST API             │
└─────────────────────┬───────────────────────┘
                      ▼
┌─────────────────────────────────────────────┐
│           FastAPI Gateway                    │
│  Memory API / Retrieval API / WebSocket      │
└─────────────────────┬───────────────────────┘
                      ▼
┌─────────────────────────────────────────────┐
│              Core Services                   │
│  Memory Pipeline / Retrieval Engine          │
│  Association Manager / Background Workers    │
│  LLM Abstraction Layer                       │
└─────────────────────┬───────────────────────┘
                      ▼
┌─────────────────────────────────────────────┐
│              Storage Layer                   │
│  Qdrant / Neo4j / PostgreSQL / Redis /       │
│  SQLite (archive) / Local Files              │
└─────────────────────────────────────────────┘
```

## 技术栈

| 组件 | 选型 |
|------|------|
| Web 框架 | FastAPI |
| 任务队列 | Celery + Redis |
| 向量数据库 | Qdrant |
| 图数据库 | Neo4j Community |
| 关系型数据库 | PostgreSQL |
| 缓存 | Redis |
| 文本 Embedding | BGE-M3 |
| 图像 Embedding | SigLIP |
| 音频 Embedding | CLAP |
| LLM | Qwen2.5 (可配置) |
| CLI | Typer + Rich |

## 开发

```bash
# 开发环境
make dev
source .venv/bin/activate

# 启动基础设施
make up

# 运行测试
make test

# 代码检查
make lint
make format
```

## 项目结构

```
membrain/
├── src/membrain/          # 核心服务
│   ├── api/               # API 路由
│   ├── core/              # 核心业务逻辑
│   │   ├── pipeline/      # 记忆管线
│   │   ├── retrieval/     # 检索引擎
│   │   ├── association/   # 关联管理
│   │   └── consolidation/ # 巩固/遗忘/归档
│   ├── llm/               # LLM 抽象层
│   ├── storage/           # 存储抽象层
│   ├── models/            # 数据模型
│   ├── workers/           # Celery 后台任务
│   ├── cli/               # CLI 工具
│   ├── security/          # 安全模块
│   └── utils/             # 工具函数
├── sdk/                   # Python SDK
├── admin/                 # 管理后台 (Web UI)
├── tests/                 # 测试
├── config/                # 配置文件
├── migrations/            # 数据库迁移
├── scripts/               # 工具脚本
└── docs/                  # 文档
```

## 许可证

[Apache License 2.0](LICENSE)

## 致谢

MemBrain 的设计理念来源于人脑记忆系统的神经科学研究成果，特别是：
- 海马体的记忆编码与巩固机制
- 杏仁核的情绪调制效应
- Ebbinghaus 遗忘曲线
- 激活扩散理论 (Spreading Activation)
