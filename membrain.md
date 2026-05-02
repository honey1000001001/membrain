# MemBrain — 项目规划书

> **关联记忆引擎：为 AI Agent 构建类人脑的长期记忆系统**
>
> 版本：v1.0
> 日期：2026-05-02
> 项目负责人：[lele0120]
> 开发模式：项目经理 + AI Agent 协作开发
> 开源协议：Apache License 2.0

---

## 目录

- [1. 项目概述](#1-项目概述)
- [2. 核心设计原则](#2-核心设计原则)
- [3. 技术架构](#3-技术架构)
- [4. 技术栈选型](#4-技术栈选型)
- [5. 数据模型设计](#5-数据模型设计)
- [6. 模块规格说明](#6-模块规格说明)
- [7. API 接口设计](#7-api-接口设计)
- [8. CLI 命令行工具设计](#8-cli-命令行工具设计)
- [9. Python SDK 设计](#9-python-sdk-设计)
- [10. 开发阶段规划](#10-开发阶段规划)
- [11. 测试策略](#11-测试策略)
- [12. 部署方案](#12-部署方案)
- [13. 性能要求与容量规划](#13-性能要求与容量规划)
- [14. 安全与隐私](#14-安全与隐私)
- [15. 开源运营](#15-开源运营)
- [16. 风险评估与应对](#16-风险评估与应对)
- [附录](#附录)

---

## 1. 项目概述

### 1.1 项目背景

当前 AI Agent 的记忆系统普遍采用"对话摘要 + 语义检索"的简单模式，存在以下根本性缺陷：

| 缺陷 | 说明 |
|------|------|
| **无关联性** | 记忆之间相互孤立，无法像人脑一样通过一个线索联想到相关记忆 |
| **无遗忘机制** | 记忆无限堆积，重要记忆和琐碎信息同等对待，十年后检索效率退化 |
| **单模态** | 仅支持文本记忆，无法处理图片、音频、视频等多模态信息 |
| **无情绪感知** | 无法区分情感深刻的记忆和日常琐事 |
| **厂商绑定** | 深度依赖特定 LLM 厂商的 API，无法自主控制 |

人脑的记忆系统为我们提供了启发：海马体将多感官通道的特征片段绑定在一起形成记忆索引；杏仁核对情绪强烈的事件优先编码；睡眠中的巩固过程将短期记忆转化为长期记忆；遗忘机制则让不重要的记忆自然衰减。本项目旨在将这些生物学机制工程化，构建一个真正具备联想能力的 AI 记忆系统。

### 1.2 项目目标

构建一个**开源的、可独立部署的关联记忆微服务**，为 AI Agent 提供类人脑的长期记忆能力：

| 目标 | 说明 |
|------|------|
| 关联记忆 | 通过多维线索实现跨记忆的联想检索（"闻到咖啡味 → 想起咖啡馆的对话"） |
| 多模态 | 支持文本、图片、音频、视频的记忆编码与跨模态检索 |
| 情绪感知 | 情绪强烈的记忆优先编码、衰减更慢 |
| 遗忘机制 | 模拟人脑遗忘曲线，自动衰减不重要的记忆 |
| 厂商无关 | LLM 后端可配置，支持本地模型或任意 API 服务 |
| 十年记忆 | 单用户支持至少十年的长期记忆积累（约 36,500 条） |
| 边缘友好 | 可在消费级硬件上运行，不强制依赖 GPU |

### 1.3 目标用户

- **个人 AI Agent 用户**：需要 Agent 长期记住个人经历、偏好和重要事件
- **AI Agent 开发者**：需要为自己的 Agent 产品接入记忆能力
- **研究者**：对 AI 记忆系统、认知科学与 AI 交叉领域感兴趣

### 1.4 项目范围

**包含：**

- 记忆的编码、存储、检索、关联、巩固、遗忘全生命周期
- 多模态输入处理（文本/图片/音频/视频）
- 独立的 RESTful API + WebSocket 接口
- CLI 命令行管理工具
- Python SDK
- 管理后台（Web UI）的记忆浏览、搜索、手动编辑、手动遗忘
- Docker Compose 一键部署

**不包含：**

- AI Agent 本身的对话/推理能力（MemBrain 只提供记忆层）
- LLM 模型的训练或微调（Phase 5 可选探索）
- 企业级多租户、权限管理、审计日志
- 移动端 App

### 1.5 项目命名

**MemBrain** — Memory + Brain 的双关，同时也是 Membrane（脑膜）的谐音。

---

## 2. 核心设计原则

### 2.1 仿生设计：从人脑到工程

系统架构的核心设计哲学是**映射人脑记忆机制**。以下是人脑记忆系统的关键机制与 MemBrain 组件的对应关系：

**人脑记忆的分类与映射：**

| 人脑记忆系统 | 特征 | MemBrain 映射 |
|-------------|------|--------------|
| 感觉记忆 | 毫秒级，原始感官输入 | 输入层的原始数据 |
| 工作记忆 | 短暂，容量有限（~7项），用于当下推理 | LLM 的上下文窗口（不在 MemBrain 范围内） |
| 长期记忆 - 情景记忆 | 特定时空下的亲身经历 | MemoryRecord（核心） |
| 长期记忆 - 语义记忆 | 抽象知识和事实 | 知识图谱中的实体和概念 |
| 长期记忆 - 程序性记忆 | 技能和习惯 | 工具调用模式、prompt 模板 |

**人脑记忆的关键机制与工程实现：**

| 人脑机制 | 生物学基础 | MemBrain 工程实现 |
|----------|-----------|------------------|
| 特征绑定 | 海马体将多感官特征绑定为一个记忆索引 | 多模态编码融合 + 多维线索提取 |
| 模式完成 | 一个足够强的线索能"补全"整个记忆场景 | 三通道检索 + 激活扩散 |
| 情绪调制 | 杏仁核对情绪事件优先编码和巩固 | Emotion Analyzer + Salience Scorer |
| 巩固 | 睡眠中海马体重放记忆，转移到新皮层 | 后台 Consolidation Engine |
| 遗忘 | 不被访问的记忆自然衰减 | Decay Engine + 归档机制 |
| 突触强化 | 反复激活的突触连接增强 | 关联强度自动强化 |

### 2.2 工程原则

| 原则 | 说明 |
|------|------|
| **厂商无关** | 所有 LLM/Embedding 调用通过抽象接口，可替换任意实现 |
| **模块可替换** | 每个组件可独立替换（如将 Qdrant 替换为 Milvus） |
| **CPU 优先** | 默认配置可在纯 CPU 环境运行，GPU 为可选加速 |
| **渐进增强** | 系统在缺少某些组件时可降级运行（如无图谱时仅用向量检索） |
| **数据所有权** | 用户数据完全由用户控制，支持导出和彻底删除 |
| **可观测性** | 所有操作有日志、指标可追踪 |

### 2.3 分层记忆设计

映射人脑的多层级记忆系统，MemBrain 的记忆按生命周期分为四个层级：

```
┌─────────────────────────────────────────┐
│  Level 0: 工作记忆 (Context Window)      │  ← LLM 上下文，不在 MemBrain 范围
├─────────────────────────────────────────┤
│  Level 1: 短期记忆 (Episodic Buffer)     │  ← 当前会话的临时记忆缓存
│  存储位置: Redis                          │
│  生命周期: 会话结束 → 评估是否提升         │
├─────────────────────────────────────────┤
│  Level 2: 中期记忆 (Active Memories)     │  ← 近期记忆，频繁检索
│  存储位置: Qdrant + Neo4j + PostgreSQL   │
│  生命周期: 数天到数月，按衰减曲线处理      │
├─────────────────────────────────────────┤
│  Level 3: 长期记忆 (Consolidated)        │  ← 反复访问/高重要性，已巩固
│  存储位置: 同上，consolidation_level=1.0  │
│  生命周期: 数年到永久，衰减极慢            │
├─────────────────────────────────────────┤
│  Level 4: 归档记忆 (Archived)            │  ← 极少访问，冷存储
│  存储位置: 压缩文件（SQLite）             │
│  生命周期: 保留但不参与常规检索            │
└─────────────────────────────────────────┘
```

---

## 3. 技术架构

### 3.1 系统架构图

```
┌──────────────────────────────────────────────────────────────────┐
│                        外部调用方                                  │
│  AI Agent ─── Python SDK ─── REST API ─── CLI 工具               │
└───────────────────────────┬──────────────────────────────────────┘
                            │
                            ▼
┌──────────────────────────────────────────────────────────────────┐
│                    API Gateway (FastAPI)                          │
│                                                                  │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────────┐    │
│  │ Memory   │  │ Retrieval│  │ Manage   │  │ WebSocket    │    │
│  │ API      │  │ API      │  │ API      │  │ (实时推送)    │    │
│  └────┬─────┘  └────┬─────┘  └────┬─────┘  └──────┬───────┘    │
└───────┼──────────────┼──────────────┼───────────────┼────────────┘
        │              │              │               │
        ▼              ▼              ▼               ▼
┌──────────────────────────────────────────────────────────────────┐
│                      核心服务层                                    │
│                                                                  │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │              Memory Pipeline (记忆管线)                    │   │
│  │  Modality Encoder → Cue Extractor → Emotion Analyzer     │   │
│  │  → Salience Scorer → Association Builder                  │   │
│  └──────────────────────────────────────────────────────────┘   │
│                                                                  │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │              Retrieval Engine (检索引擎)                   │   │
│  │  Semantic Channel + Cue Channel + Emotion Channel         │   │
│  │  → Spreading Activation → Fusion Ranker                   │   │
│  └──────────────────────────────────────────────────────────┘   │
│                                                                  │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │              Association Manager (关联管理)                │   │
│  │  实时关联建立 / 关联发现 / 关联强化                         │   │
│  └──────────────────────────────────────────────────────────┘   │
│                                                                  │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │              Background Workers (后台任务)                 │   │
│  │  Consolidation Engine / Decay Engine / Archive Engine     │   │
│  └──────────────────────────────────────────────────────────┘   │
│                                                                  │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │              LLM Abstraction Layer (LLM 抽象层)           │   │
│  │  Ollama / llama.cpp / OpenAI Compatible / Custom          │   │
│  └──────────────────────────────────────────────────────────┘   │
└──────────────────────────────────────────────────────────────────┘
                            │
                            ▼
┌──────────────────────────────────────────────────────────────────┐
│                      存储层                                       │
│                                                                  │
│  ┌──────────────┐  ┌──────────────┐  ┌────────────────────┐    │
│  │   Qdrant     │  │   Neo4j      │  │   PostgreSQL       │    │
│  │   向量存储    │  │   关联图谱    │  │   元数据 + 审计     │    │
│  └──────────────┘  └──────────────┘  └────────────────────┘    │
│                                                                  │
│  ┌──────────────┐  ┌──────────────┐  ┌────────────────────┐    │
│  │   Redis      │  │   本地文件    │  │   SQLite (归档)    │    │
│  │   缓存+队列   │  │   媒体文件    │  │   冷存储           │    │
│  └──────────────┘  └──────────────┘  └────────────────────┘    │
└──────────────────────────────────────────────────────────────────┘
```

### 3.2 记忆写入流程

```
Agent 调用写入接口
    │
    ▼
[1] 输入预处理
    ├── 文本 → 直接进入
    ├── 图片 → SigLIP 编码 + 视觉描述生成
    ├── 音频 → Whisper 转写 + CLAP 编码
    └── 视频 → 关键帧提取 → 逐帧 SigLIP + 音轨 CLAP
    │
    ▼
[2] 记忆价值判断（LLM）
    ├── 不值得 → 丢弃或仅存入短期缓冲
    └── 值得 → 继续
    │
    ▼
[3] 多模态编码融合
    ├── 文本 Embedding (BGE-M3)
    ├── 视觉 Embedding (SigLIP)
    ├── 音频 Embedding (CLAP)
    └── 加权融合 → 统一 Embedding (1024d)
    │
    ▼
[4] 线索提取（LLM 结构化输出）
    ├── 主题标签 (5-10 个)
    ├── 实体识别 (人名/地名/组织)
    ├── 场景描述
    ├── 感官线索 (视觉/听觉/嗅觉推断)
    └── 因果关系
    │
    ▼
[5] 情绪分析（LLM）
    ├── 主情绪 + 次情绪
    └── valence / arousal / intensity
    │
    ▼
[6] 重要性评估（规则引擎）
    └── 综合情绪强度 + 内容独特性 + 媒体丰富度
    │
    ▼
[7] 写入存储
    ├── Qdrant: 存储 Embedding + 元数据
    ├── Neo4j: 创建 Memory 节点
    ├── PostgreSQL: 存储完整记录
    └── 本地文件系统: 存储原始媒体文件
    │
    ▼
[8] 建立关联
    ├── 实时: 时间关联 + 语义关联 + 实体关联
    └── 异步: 情绪关联 + 场景关联 + 因果关联 (后台任务)
    │
    ▼
[9] 返回响应: memory_id + 编码状态
```

### 3.3 记忆检索流程

```
Agent 调用检索接口
    │
    ▼
[1] 查询预处理
    ├── 提取当前输入的线索（同写入流程步骤 4）
    ├── 分析当前情绪状态
    └── 生成查询 Embedding
    │
    ▼
[2] 三通道并行检索
    ├── 通道A (语义): Qdrant 向量相似度 → Top-10
    ├── 通道B (线索): PostgreSQL/Neo4j 线索匹配 → Top-10
    └── 通道C (情绪): 情绪空间邻近 → Top-5
    │
    ▼
[3] 激活扩散
    ├── 以三通道候选为种子节点
    ├── 沿 Neo4j 关联边扩散（最大 3 跳）
    └── 衰减系数: strength × 0.6^depth
    │
    ▼
[4] 候选合并 + 去重
    └── 同一条记忆被多个通道命中时合并分数
    │
    ▼
[5] 融合排序
    ├── score = α·semantic + β·cue + γ·emotion
    │         + δ·salience + ε·recency + ζ·access
    └── 取 Top-K (默认 K=5)
    │
    ▼
[6] 上下文组装
    ├── 将 Top-K 记忆格式化为结构化文本
    └── 包含: 摘要、时间、情绪标签、关联线索、检索路径
    │
    ▼
[7] 记录检索日志（用于巩固引擎的关联强化）
    │
    ▼
[8] 返回结果
```

---

## 4. 技术栈选型

### 4.1 核心服务

| 组件 | 选型 | 版本要求 | 说明 |
|------|------|---------|------|
| Web 框架 | **FastAPI** | ≥0.100 | 异步支持好，自动 OpenAPI 文档 |
| 任务队列 | **Celery** | ≥5.3 | 后台巩固/遗忘/关联发现任务 |
| 消息代理 | **Redis** | ≥7.0 | 同时用于缓存和 Celery broker |
| 配置管理 | **Pydantic Settings** | ≥2.0 | 类型安全的配置管理 |

### 4.2 存储

| 组件 | 选型 | 版本要求 | 说明 |
|------|------|---------|------|
| 向量数据库 | **Qdrant** | ≥1.8 | Rust 实现，单机百万级，支持元数据过滤 |
| 图数据库 | **Neo4j Community** | ≥5.15 | 关联图谱，社区版免费 |
| 关系型数据库 | **PostgreSQL** | ≥16 | 元数据存储，审计日志 |
| 缓存 | **Redis** | ≥7.0 | 热记忆缓存，会话缓冲 |
| 归档存储 | **SQLite** | ≥3.40 | 冷记忆归档，单文件便于备份 |

### 4.3 AI 模型

| 功能 | 默认模型 | 备选模型 | 运行方式 |
|------|---------|---------|---------|
| 文本 Embedding | **BGE-M3** (BAAI) | GTE, E5-Mistral | CPU (ONNX) 或 GPU |
| 图像 Embedding | **SigLIP-SO400M** | CLIP-ViT-L | CPU (ONNX) 或 GPU |
| 音频 Embedding | **CLAP** (LAION) | — | CPU (ONNX) 或 GPU |
| 语音转写 | **Whisper-small** | Whisper-large-v3 | CPU 或 GPU (faster-whisper) |
| LLM (线索提取/情绪分析) | **Qwen2.5-7B** | 任意 OpenAI 兼容模型 | Ollama / llama.cpp / API |
| 图像描述 | **LLaVA-1.6-7B** | Qwen-VL-Chat | Ollama / 本地 |

### 4.4 CLI 工具

| 组件 | 选型 | 说明 |
|------|------|------|
| 命令框架 | **Typer** | 基于 Click，类型安全，自动生成帮助 |
| 终端美化 | **Rich** | 表格、树状图、进度条、语法高亮 |
| 交互输入 | **Prompt Toolkit** | 自动补全、历史记录 |
| HTTP 客户端 | **httpx** | 异步 HTTP，与 API 通信 |

### 4.5 LLM 抽象层配置

所有 LLM/Embedding 调用通过配置文件指定，不绑定任何厂商：

```yaml
# config/default.yaml
llm:
  provider: "ollama"  # 可选: ollama | llamacpp | openai_compatible | vllm

  ollama:
    base_url: "http://localhost:11434"
    model: "qwen2.5:7b"

  llamacpp:
    model_path: "/models/qwen2.5-7b-instruct-q4_k_m.gguf"
    n_ctx: 8192
    n_gpu_layers: 0  # 0 = 纯 CPU

  openai_compatible:
    base_url: "https://api.example.com/v1"
    api_key: "${LLM_API_KEY}"
    model: "qwen2.5-7b-instruct"

embedding:
  text:
    provider: "local"  # local | api
    model: "BAAI/bge-m3"
    device: "cpu"      # cpu | cuda | mps
    dimension: 1024

  image:
    provider: "local"
    model: "google/siglip-so400m-patch14-384"
    device: "cpu"
    dimension: 768

  audio:
    provider: "local"
    model: "laion/larger_clap_music_and_speech"
    device: "cpu"
    dimension: 512
```

### 4.6 项目目录结构

```
membrain/
├── README.md
├── LICENSE                          # Apache 2.0
├── pyproject.toml
├── docker-compose.yml               # 一键部署
├── docker-compose.gpu.yml           # GPU 加速版
├── Makefile
├── .env.example
│
├── config/
│   ├── default.yaml                 # 默认配置
│   ├── cpu.yaml                     # CPU 优化配置
│   └── gpu.yaml                     # GPU 加速配置
│
├── src/membrain/
│   ├── __init__.py
│   ├── main.py                      # FastAPI 应用入口
│   ├── config.py                    # Pydantic 配置模型
│   ├── dependencies.py              # FastAPI 依赖注入
│   │
│   ├── api/                         # API 路由
│   │   ├── v1/
│   │   │   ├── memories.py          # 记忆 CRUD
│   │   │   ├── retrieval.py         # 记忆检索
│   │   │   ├── associations.py      # 关联管理
│   │   │   ├── admin.py             # 管理接口
│   │   │   └── health.py            # 健康检查
│   │   └── schemas/                 # 请求/响应模型
│   │
│   ├── core/                        # 核心业务逻辑
│   │   ├── pipeline/
│   │   │   ├── encoder.py           # 多模态编码器
│   │   │   ├── fusion.py            # 多模态融合
│   │   │   ├── cue_extractor.py     # 线索提取
│   │   │   ├── emotion.py           # 情绪分析
│   │   │   └── salience.py          # 重要性评估
│   │   ├── retrieval/
│   │   │   ├── semantic.py          # 语义检索通道
│   │   │   ├── cue_match.py         # 线索匹配通道
│   │   │   ├── emotion.py           # 情绪共振通道
│   │   │   ├── spreading.py         # 激活扩散
│   │   │   └── ranker.py            # 融合排序
│   │   ├── association/
│   │   │   ├── builder.py           # 关联建立
│   │   │   ├── discovery.py         # 关联发现
│   │   │   └── strength.py          # 关联强度计算
│   │   ├── consolidation/
│   │   │   ├── consolidator.py      # 巩固引擎
│   │   │   ├── decay.py             # 遗忘引擎
│   │   │   └── archiver.py          # 归档引擎
│   │   └── memory_manager.py        # 记忆生命周期管理
│   │
│   ├── llm/                         # LLM 抽象层
│   │   ├── base.py                  # 抽象基类
│   │   ├── ollama.py                # Ollama 适配器
│   │   ├── llamacpp.py              # llama.cpp 适配器
│   │   ├── openai_compat.py         # OpenAI 兼容适配器
│   │   ├── embedding.py             # Embedding 模型管理
│   │   └── factory.py               # 工厂模式创建
│   │
│   ├── storage/                     # 存储抽象层
│   │   ├── base.py                  # 抽象基类
│   │   ├── qdrant_store.py          # Qdrant 实现
│   │   ├── neo4j_store.py           # Neo4j 实现
│   │   ├── postgres_store.py        # PostgreSQL 实现
│   │   ├── redis_cache.py           # Redis 缓存
│   │   ├── file_store.py            # 本地文件存储
│   │   └── archive_store.py         # SQLite 归档
│   │
│   ├── models/                      # 数据模型
│   │   ├── memory.py
│   │   ├── cues.py
│   │   ├── emotion.py
│   │   ├── association.py
│   │   └── enums.py
│   │
│   ├── workers/                     # Celery 后台任务
│   │   ├── celery_app.py
│   │   ├── consolidation.py
│   │   ├── decay.py
│   │   ├── association_discovery.py
│   │   └── archive.py
│   │
│   ├── cli/                         # CLI 命令行工具
│   │   ├── __init__.py
│   │   ├── main.py                  # Typer 主入口
│   │   ├── app.py                   # Typer App 配置
│   │   ├── commands/
│   │   │   ├── service.py           # membrain service
│   │   │   ├── memory.py            # membrain memory
│   │   │   ├── graph.py             # membrain graph
│   │   │   ├── brain.py             # membrain brain
│   │   │   ├── llm_cmd.py           # membrain llm
│   │   │   ├── benchmark.py         # membrain benchmark
│   │   │   ├── dev.py               # membrain dev
│   │   │   └── config_cmd.py        # membrain config
│   │   ├── formatters/
│   │   │   ├── tables.py            # Rich 表格
│   │   │   ├── trees.py             # 树状图
│   │   │   ├── timeline.py          # 时间线视图
│   │   │   ├── stats.py             # 统计面板
│   │   │   └── json_fmt.py          # JSON 输出
│   │   └── utils/
│   │       ├── client.py            # API 客户端封装
│   │       ├── docker.py            # Docker Compose 封装
│   │       ├── confirm.py           # 危险操作确认
│   │       └── progress.py          # 进度条
│   │
│   ├── security/                    # 安全与加密
│   │   ├── encryption.py            # AES-256 数据加密
│   │   ├── auth.py                  # API 认证
│   │   └── privacy.py               # 隐私管理（遗忘权）
│   │
│   └── utils/                       # 工具函数
│       ├── text.py
│       ├── media.py
│       ├── math.py
│       └── logging.py
│
├── sdk/
│   └── membrain_sdk/
│       ├── __init__.py
│       ├── client.py                # Python SDK 客户端
│       ├── models.py                # SDK 数据模型
│       └── exceptions.py
│
├── admin/                           # 管理后台 (Web UI)
│   ├── package.json
│   ├── src/
│   │   ├── App.vue
│   │   ├── views/
│   │   │   ├── MemoryList.vue
│   │   │   ├── MemoryDetail.vue
│   │   │   ├── GraphView.vue
│   │   │   ├── Timeline.vue
│   │   │   └── Settings.vue
│   │   └── components/
│   └── dist/
│
├── migrations/                      # 数据库迁移
│   ├── alembic/
│   │   └── versions/
│   └── alembic.ini
│
├── tests/
│   ├── unit/
│   │   ├── test_cue_extractor.py
│   │   ├── test_emotion_analyzer.py
│   │   ├── test_salience_scorer.py
│   │   ├── test_fusion_ranker.py
│   │   ├── test_spreading_activation.py
│   │   ├── test_decay_engine.py
│   │   └── test_consolidation.py
│   ├── integration/
│   │   ├── test_memory_pipeline.py
│   │   ├── test_retrieval_engine.py
│   │   ├── test_association_builder.py
│   │   └── test_end_to_end.py
│   ├── performance/
│   │   ├── test_retrieval_latency.py
│   │   ├── test_write_throughput.py
│   │   └── test_10year_scale.py
│   ├── cli/
│   │   ├── test_service_commands.py
│   │   ├── test_memory_commands.py
│   │   └── test_graph_commands.py
│   └── fixtures/
│       ├── sample_conversations.json
│       ├── sample_images/
│       └── sample_audio/
│
├── scripts/
│   ├── setup.sh
│   ├── seed_data.py
│   ├── benchmark.py
│   └── migration_helper.py
│
└── docs/
    ├── architecture.md
    ├── api_reference.md
    ├── cli_reference.md
    ├── deployment.md
    ├── configuration.md
    ├── development.md
    └── changelog.md
```

---

## 5. 数据模型设计

### 5.1 核心 Python 数据模型

```python
# src/membrain/models/enums.py

from enum import Enum


class SourceType(str, Enum):
    """记忆来源类型"""
    CONVERSATION = "conversation"    # 对话中产生
    OBSERVATION = "observation"      # Agent 主动观察（如用户发送的照片）
    REFLECTION = "reflection"        # Agent 反思生成（如总结性记忆）
    USER_INPUT = "user_input"        # 用户主动告知
    EXTERNAL = "external"            # 外部系统推送


class ModalityType(str, Enum):
    """模态类型"""
    TEXT = "text"
    IMAGE = "image"
    AUDIO = "audio"
    VIDEO = "video"
    MULTIMODAL = "multimodal"


class MemoryLevel(str, Enum):
    """记忆层级"""
    SHORT_TERM = "short_term"
    MEDIUM_TERM = "medium_term"
    LONG_TERM = "long_term"
    ARCHIVED = "archived"


class AssociationType(str, Enum):
    """关联类型"""
    TEMPORAL = "temporal"            # 时间邻近
    CAUSAL = "causal"                # 因果关系
    EMOTIONAL = "emotional"          # 情绪相似
    THEMATIC = "thematic"            # 主题相关
    ENTITY_SHARED = "entity_shared"  # 共享实体
    SCENE_SHARED = "scene_shared"    # 场景相似
    SENSORY = "sensory"              # 感官相似
    CONTRASTIVE = "contrastive"      # 对比关系
```

```python
# src/membrain/models/emotion.py

from pydantic import BaseModel, Field


class EmotionProfile(BaseModel):
    """情绪画像"""
    primary: str                                  # 主情绪
    secondary: str | None = None                  # 次情绪
    valence: float = Field(ge=-1.0, le=1.0)      # 效价: -1(消极) ~ 1(积极)
    arousal: float = Field(ge=0.0, le=1.0)       # 唤醒度: 0(平静) ~ 1(激动)
    intensity: float = Field(ge=0.0, le=1.0)     # 强度: 0(淡) ~ 1(强烈)
    emotion_vector: list[float] = Field(          # [valence, arousal] 归一化
        default_factory=lambda: [0.0, 0.0]
    )
```

```python
# src/membrain/models/cues.py

from pydantic import BaseModel, Field


class Entity(BaseModel):
    """实体"""
    name: str
    entity_type: str                     # 人物 | 地点 | 组织 | 事件 | 作品 | 其他
    confidence: float = Field(ge=0.0, le=1.0)


class SensoryCues(BaseModel):
    """感官线索"""
    visual: list[str] = Field(default_factory=list)     # ["暖色调", "木质桌面"]
    auditory: list[str] = Field(default_factory=list)   # ["爵士乐", "雨声"]
    olfactory: list[str] = Field(default_factory=list)  # ["咖啡香"] (推断)
    tactile: list[str] = Field(default_factory=list)    # ["温暖"] (推断)
    mood_visual: str | None = None                      # "暖色调, 低饱和度"
    dominant_colors: list[str] = Field(default_factory=list)


class MemoryCues(BaseModel):
    """关联线索集合 — 实现"闻到咖啡味想起事情"的核心"""
    topics: list[str] = Field(default_factory=list)
    entities: list[Entity] = Field(default_factory=list)
    scene: str | None = None
    sensory: SensoryCues = Field(default_factory=SensoryCues)
    emotion_tags: list[str] = Field(default_factory=list)
    cause: str | None = None
    consequence: str | None = None
    temporal_marker: str | None = None
```

```python
# src/membrain/models/memory.py

from __future__ import annotations
from datetime import datetime
from uuid import UUID, uuid4
from pydantic import BaseModel, Field
from .enums import SourceType, ModalityType, MemoryLevel
from .emotion import EmotionProfile
from .cues import MemoryCues


class MediaReference(BaseModel):
    """媒体文件引用"""
    file_id: UUID = Field(default_factory=uuid4)
    file_path: str
    file_type: str                       # MIME type
    file_size_bytes: int
    thumbnail_path: str | None = None
    duration_seconds: float | None = None
    description: str | None = None
    embedding_id: str | None = None      # Qdrant point ID


class EmbeddingSet(BaseModel):
    """多模态 Embedding 集合"""
    text: list[float] | None = None       # 1024d
    visual: list[float] | None = None     # 768d
    audio: list[float] | None = None      # 512d
    fused: list[float] = Field(default_factory=list)  # 1024d
    qdrant_point_id: str | None = None


class MemoryRecord(BaseModel):
    """记忆记录 — 核心数据模型"""

    # === 基础标识 ===
    memory_id: UUID = Field(default_factory=uuid4)
    user_id: str
    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)
    source_type: SourceType
    modality_type: ModalityType

    # === 内容 ===
    content_text: str | None = None
    content_media: list[MediaReference] = Field(default_factory=list)
    summary: str = ""

    # === Embedding ===
    embeddings: EmbeddingSet = Field(
        default_factory=lambda: EmbeddingSet(fused=[])
    )

    # === 关联线索 ===
    cues: MemoryCues = Field(default_factory=MemoryCues)

    # === 情绪 ===
    emotion: EmotionProfile = Field(
        default_factory=lambda: EmotionProfile(
            primary="neutral", valence=0.0, arousal=0.0, intensity=0.0
        )
    )

    # === 重要性 ===
    salience: float = Field(default=0.5, ge=0.0, le=1.0)

    # === 记忆层级与巩固 ===
    memory_level: MemoryLevel = MemoryLevel.MEDIUM_TERM
    consolidation_level: float = Field(default=0.0, ge=0.0, le=1.0)

    # === 访问记录 ===
    access_count: int = 0
    last_accessed_at: datetime | None = None

    # === 衰减 ===
    decay_factor: float = Field(default=1.0, ge=0.0, le=1.0)

    # === 原始上下文 ===
    conversation_id: str | None = None
    turn_index: int | None = None

    # === 加密 ===
    is_encrypted: bool = False
    encryption_key_id: str | None = None
```

```python
# src/membrain/models/association.py

from datetime import datetime
from uuid import UUID, uuid4
from pydantic import BaseModel, Field
from .enums import AssociationType


class Association(BaseModel):
    """记忆关联 — 图谱中的边"""
    association_id: UUID = Field(default_factory=uuid4)
    source_memory_id: UUID
    target_memory_id: UUID
    association_type: AssociationType
    strength: float = Field(default=0.5, ge=0.0, le=1.0)
    shared_cues: list[str] = Field(default_factory=list)
    description: str | None = None
    created_at: datetime = Field(default_factory=datetime.utcnow)
    last_reinforced_at: datetime | None = None
    reinforcement_count: int = 0
```

```python
# src/membrain/models/retrieval.py

from datetime import datetime
from uuid import UUID, uuid4
from pydantic import BaseModel, Field
from .memory import MemoryRecord


class RetrievalQuery(BaseModel):
    """检索查询"""
    text: str | None = None
    image_paths: list[str] = Field(default_factory=list)
    audio_path: str | None = None
    explicit_topics: list[str] = Field(default_factory=list)
    explicit_emotion: str | None = None
    top_k: int = Field(default=5, ge=1, le=50)
    time_range_start: datetime | None = None
    time_range_end: datetime | None = None
    min_salience: float = Field(default=0.0, ge=0.0, le=1.0)
    include_archived: bool = False
    weights: dict[str, float] | None = None


class ScoredMemory(BaseModel):
    """带分数的检索结果"""
    memory: MemoryRecord
    final_score: float
    semantic_score: float = 0.0
    cue_score: float = 0.0
    emotion_score: float = 0.0
    salience_score: float = 0.0
    recency_score: float = 0.0
    access_score: float = 0.0
    retrieval_path: list[str] = Field(default_factory=list)


class RetrievalResult(BaseModel):
    """检索结果"""
    query_id: UUID = Field(default_factory=uuid4)
    results: list[ScoredMemory]
    total_candidates: int
    retrieval_time_ms: float
    channels_used: list[str]
```

### 5.2 PostgreSQL 表结构

```sql
-- 用户表
CREATE TABLE users (
    user_id         VARCHAR(128) PRIMARY KEY,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    encryption_key  BYTEA,            -- AES-256 密钥 (用主密钥加密存储)
    preferences     JSONB DEFAULT '{}'::JSONB,
    memory_count    INTEGER DEFAULT 0
);

-- 主记忆表
CREATE TABLE memories (
    memory_id       UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id         VARCHAR(128) NOT NULL REFERENCES users(user_id),
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    source_type     VARCHAR(32) NOT NULL,
    modality_type   VARCHAR(32) NOT NULL,

    -- 内容 (加密存储)
    content_text    TEXT,
    content_media   JSONB DEFAULT '[]'::JSONB,
    summary         TEXT NOT NULL DEFAULT '',

    -- 线索 (结构化存储，用于 SQL 查询)
    topics          TEXT[] DEFAULT '{}',
    entities        JSONB DEFAULT '[]'::JSONB,
    scene           TEXT,
    emotion_tags    TEXT[] DEFAULT '{}',
    sensory_cues    JSONB DEFAULT '{}'::JSONB,

    -- 情绪
    emotion_primary     VARCHAR(64),
    emotion_secondary   VARCHAR(64),
    emotion_valence     FLOAT DEFAULT 0.0,
    emotion_arousal     FLOAT DEFAULT 0.0,
    emotion_intensity   FLOAT DEFAULT 0.0,

    -- 重要性与巩固
    salience            FLOAT DEFAULT 0.5,
    memory_level        VARCHAR(32) DEFAULT 'medium_term',
    consolidation_level FLOAT DEFAULT 0.0,

    -- 访问与衰减
    access_count        INTEGER DEFAULT 0,
    last_accessed_at    TIMESTAMPTZ,
    decay_factor        FLOAT DEFAULT 1.0,

    -- 上下文
    conversation_id     VARCHAR(128),
    turn_index          INTEGER,

    -- 加密
    is_encrypted        BOOLEAN DEFAULT FALSE,
    encryption_key_id   VARCHAR(128)
);

CREATE INDEX idx_memories_user_id ON memories(user_id);
CREATE INDEX idx_memories_created_at ON memories(user_id, created_at DESC);
CREATE INDEX idx_memories_salience ON memories(user_id, salience DESC);
CREATE INDEX idx_memories_level ON memories(user_id, memory_level);
CREATE INDEX idx_memories_topics ON memories USING GIN(topics);
CREATE INDEX idx_memories_emotion_tags ON memories USING GIN(emotion_tags);
CREATE INDEX idx_memories_access ON memories(user_id, last_accessed_at DESC NULLS LAST);

-- 关联表 (与 Neo4j 同步，PostgreSQL 作为备份)
CREATE TABLE associations (
    association_id      UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    source_memory_id    UUID NOT NULL REFERENCES memories(memory_id) ON DELETE CASCADE,
    target_memory_id    UUID NOT NULL REFERENCES memories(memory_id) ON DELETE CASCADE,
    association_type    VARCHAR(32) NOT NULL,
    strength            FLOAT NOT NULL DEFAULT 0.5,
    shared_cues         TEXT[] DEFAULT '{}',
    description         TEXT,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    last_reinforced_at  TIMESTAMPTZ,
    reinforcement_count INTEGER DEFAULT 0,
    CONSTRAINT unique_association UNIQUE(source_memory_id, target_memory_id, association_type)
);

CREATE INDEX idx_assoc_source ON associations(source_memory_id);
CREATE INDEX idx_assoc_target ON associations(target_memory_id);

-- 检索日志 (用于巩固引擎分析)
CREATE TABLE retrieval_logs (
    log_id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id         VARCHAR(128) NOT NULL,
    query_id        UUID NOT NULL,
    memory_id       UUID NOT NULL REFERENCES memories(memory_id) ON DELETE CASCADE,
    score           FLOAT NOT NULL,
    retrieval_path  TEXT[] DEFAULT '{}',
    retrieved_at    TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX idx_retrieval_user_time ON retrieval_logs(user_id, retrieved_at DESC);
CREATE INDEX idx_retrieval_memory ON retrieval_logs(memory_id);

-- 审计日志
CREATE TABLE audit_logs (
    log_id      UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id     VARCHAR(128) NOT NULL,
    action      VARCHAR(64) NOT NULL,
    target_id   UUID,
    details     JSONB,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
```

### 5.3 Neo4j 图模型

```cypher
// Memory 节点 (轻量，只存检索必需字段)
CREATE (m:Memory {
    memory_id: "uuid",
    user_id: "user_001",
    created_at: datetime(),
    salience: 0.85,
    emotion_primary: "怀旧",
    emotion_valence: 0.1,
    emotion_arousal: 0.3,
    summary: "雨天在咖啡馆回忆大学时光",
    topics: ["下雨", "咖啡馆", "大学", "怀旧"],
    scene: "雨天独处咖啡馆",
    consolidation_level: 0.7,
    decay_factor: 0.9
})

// 关联边
CREATE (m1)-[:ASSOCIATED {
    type: "emotional",
    strength: 0.85,
    shared_cues: ["怀旧", "独处"],
    description: "两次都是独处时回忆过去",
    created_at: datetime(),
    reinforcement_count: 3
}]->(m2)
```

### 5.4 Qdrant 集合设计

```python
# 使用单集合 + 多命名向量 (Named Vectors)
qdrant_client.create_collection(
    collection_name="membrain_memories",
    vectors_config={
        "text": VectorParams(size=1024, distance=Distance.COSINE),
        "visual": VectorParams(size=768, distance=Distance.COSINE),
        "audio": VectorParams(size=512, distance=Distance.COSINE),
        "fused": VectorParams(size=1024, distance=Distance.COSINE),
    },
    payload_schema={
        "user_id": PayloadSchemaType.KEYWORD,
        "created_at": PayloadSchemaType.DATETIME,
        "salience": PayloadSchemaType.FLOAT,
        "memory_level": PayloadSchemaType.KEYWORD,
        "emotion_primary": PayloadSchemaType.KEYWORD,
        "topics": PayloadSchemaType.KEYWORD,
    }
)
```

---

## 6. 模块规格说明

### 6.1 模块总览

| 模块 | 编号 | 职责 | 核心接口 |
|------|------|------|---------|
| Memory Pipeline | M1 | 将原始多模态输入转化为结构化记忆记录 | `process(input) → MemoryRecord` |
| Retrieval Engine | M2 | 多通道检索 + 激活扩散 + 融合排序 | `retrieve(query) → list[ScoredMemory]` |
| Association Manager | M3 | 建立、维护、强化记忆之间的关联关系 | `build/discover/reinforce` |
| Background Workers | M4 | 巩固、遗忘、归档等后台定时任务 | Celery 任务 |
| LLM Abstraction Layer | M5 | LLM/Embedding 的统一抽象接口 | `generate/embed` |
| Security | M6 | 数据加密、认证、隐私管理 | `encrypt/auth/forget` |
| CLI | M7 | 命令行管理工具 | `membrain <command>` |

### 6.2 M1: Memory Pipeline（记忆管线）

#### M1.1 Modality Encoder（多模态编码器）

```
接口:
    encode_text(text: str) -> list[float]           # 1024d
    encode_image(image_path: str) -> list[float]    # 768d
    encode_audio(audio_path: str) -> list[float]    # 512d
    encode_video(video_path: str) -> list[FrameEmbedding]
    describe_image(image_path: str) -> str           # 图像内容描述
    transcribe_audio(audio_path: str) -> str         # 语音转文字

实现:
    - 文本: BGE-M3 通过 sentence-transformers 或 ONNX Runtime
    - 图像: SigLIP 通过 transformers 或 ONNX Runtime
    - 音频: CLAP 通过 transformers 或 ONNX Runtime
    - 视频: PySceneDetect 切分关键帧 → 逐帧 SigLIP
    - 语音转写: faster-whisper (CPU 优化)
    - 图像描述: LLaVA 通过 Ollama 或本地推理

性能要求:
    - 文本编码: < 200ms (CPU)
    - 图像编码: < 1s (CPU, ONNX)
    - 音频编码: < 2s (CPU, 30秒音频)
    - 语音转写: < 3x 实时 (CPU, faster-whisper)
```

#### M1.2 Multi-modal Fusion（多模态融合）

```
接口:
    fuse(embeddings: dict[str, list[float]]) -> list[float]

实现 (无需训练方案):
    - 各模态先通过线性层投影到 1024d
    - 加权平均 + L2 归一化
    - 权重: text=0.5, visual=0.3, audio=0.2 (可配置)

降级策略:
    - 只有文本 → 直接使用 text embedding 作为 fused
    - 缺少某个模态 → 调整其他模态权重
```

#### M1.3 Cue Extractor（线索提取器）

```
接口:
    extract_cues(text, image_descriptions, audio_transcript, llm) -> MemoryCues

实现:
    - 使用 LLM 结构化输出 (JSON mode)
    - Prompt 模板见附录 A
    - 提取维度: topics, entities, scene, sensory, emotion_tags,
                cause, consequence, temporal_marker

性能要求:
    - < 3s (本地 7B 模型)
    - 输出必须通过 Pydantic 校验, 失败重试 (最多 2 次)
```

#### M1.4 Emotion Analyzer（情绪分析器）

```
接口:
    analyze_emotion(text, image_descriptions, cues, llm) -> EmotionProfile

实现:
    - 使用 LLM 分析情绪, 输出 valence/arousal/intensity
    - Prompt 模板见附录 B

情绪分类体系:
    Plutchik 八基本情绪 + 扩展 (怀旧/尴尬/敬畏/感激/焦虑/平静)

性能要求:
    - 复用线索提取的 LLM 调用, 合并为一次调用, < 3s
```

#### M1.5 Salience Scorer（重要性评估器）

```
接口:
    compute_salience(emotion, cues, content_length, has_media) -> float

实现:
    规则引擎 (无需 LLM):
    base_score = 0.3
    + emotion.intensity * 0.3
    + 内容丰富度加分 (entities, cause/consequence, topics 数量)
    + 媒体加分 (has_media: +0.1)
    + 极端情绪加分 (|valence| > 0.7: +0.1, arousal > 0.7: +0.05)
    → clamp(base_score, 0.0, 1.0)

性能要求:
    - < 10ms (纯计算)
```

### 6.3 M2: Retrieval Engine（检索引擎）

#### M2.1 Semantic Channel（语义通道）

```
接口:
    search(query_embedding, user_id, top_k, filters) -> list[tuple[str, float]]

实现:
    - Qdrant "fused" 向量检索 + 元数据过滤

性能要求: < 50ms
```

#### M2.2 Cue Channel（线索通道）

```
接口:
    search(query_cues, user_id, top_k) -> list[tuple[str, float]]

实现:
    - PostgreSQL: topics 重叠 + emotion_tags 重叠 + scene 文本相似 (pg_trgm) + entities 匹配
    - 可选 Neo4j 扩展: 通过实体/场景节点查找关联记忆

匹配度计算:
    score = topic_overlap * 0.35 + emotion_tag_overlap * 0.25
          + scene_similarity * 0.20 + entity_overlap * 0.20

性能要求: < 100ms
```

#### M2.3 Emotion Channel（情绪通道）

```
接口:
    search(query_emotion, user_id, top_k) -> list[tuple[str, float]]

实现:
    - PostgreSQL 查询 valence/arousal 接近的记忆
    - 欧氏距离归一化

性能要求: < 50ms
```

#### M2.4 Spreading Activation（激活扩散）

```
接口:
    spread(seed_memory_ids, user_id, max_depth=3, decay_rate=0.6,
           activation_threshold=0.1) -> list[tuple[str, float]]

实现:
    Neo4j Cypher: 从种子节点出发, 沿 ASSOCIATED 边扩散
    activation = product(strength * decay_rate) per hop
    过滤 activation > threshold

性能要求: < 200ms (3跳, 万级节点)
```

#### M2.5 Fusion Ranker（融合排序器）

```
接口:
    rank(candidates, weights, current_emotion, current_time) -> list[ScoredMemory]

实现:
    final_score = (
        w_semantic * semantic_score +
        w_cue * cue_score +
        w_emotion * emotion_score +
        w_salience * salience * decay_factor +
        w_recency * recency_bonus +
        w_access * access_bonus
    )

    recency_bonus = exp(-hours_ago / (168 * emotion_dampening))
    emotion_dampening = 1.0 + memory.emotion.intensity * 2.0
    access_bonus = min(access_count / 10.0, 1.0)

默认权重:
    semantic=0.25, cue=0.25, emotion=0.20,
    salience=0.15, recency=0.10, access=0.05

性能要求: < 20ms
```

### 6.4 M3: Association Manager（关联管理器）

#### M3.1 Association Builder（实时关联建立）

```
写入新记忆时同步执行:

1. 时间关联: 同会话内其他记忆 → strength = 1.0 - (time_diff / 60min), 限 1 小时内
2. 语义关联: fused embedding 余弦相似度 > 0.7 的记忆 → strength = similarity, 限 10 条
3. 实体关联: 共享实体的记忆 → strength = shared_count / total_unique_count
```

#### M3.2 Association Discovery（关联发现，异步）

```
Celery 定时任务, 每天凌晨执行:

1. 扫描最近 7 天新增记忆
2. 与旧记忆计算 fused embedding 余弦相似度
3. > 0.65 且无关联 → LLM 分析关联类型和描述
4. confidence > 0.6 → 写入图谱
5. 每次处理 ≤ 1000 对
```

#### M3.3 Association Reinforcement（关联强化）

```
巩固引擎调用:

- 两条记忆在同一查询中被同时检索 ≥ 3 次 → strength += 0.05 * co_count
- 更新 Neo4j + PostgreSQL
```

### 6.5 M4: Background Workers（后台任务）

#### M4.1 Consolidation Engine（巩固引擎）

```
调度: 每天 02:00

逻辑:
1. 被检索 ≥ 5 次且 consolidation_level < 1.0 的记忆 → boost = 0.1 * (1.0 - current)
2. consolidation_level >= 0.8 → 升级为 LONG_TERM
3. consolidation_level < 0.1 且 access_count < 2 且存在 > 90 天 → 候选归档
4. 分析 retrieval_logs 中的共现频率 → 强化关联
```

#### M4.2 Decay Engine（遗忘引擎）

```
调度: 每天 03:00

衰减公式:
    new_decay = current_decay * exp(-days_since_access / half_life)

    half_life 基础值: 365 天
    调整因子:
        emotion.intensity > 0.7: half_life *= 3.0
        salience > 0.8: half_life *= 2.0
        consolidation_level > 0.8: half_life *= 2.0
        access_count > 10: half_life *= 1.5

    decay_factor < 0.3: 检索优先级大幅降低
    decay_factor < 0.05: 候选归档

重要: 衰减不等于删除, 用户可手动恢复
```

#### M4.3 Archive Engine（归档引擎）

```
调度: 每周日 04:00

逻辑:
1. 查找 ARCHIVED 或 decay_factor < 0.05 的记忆
2. 导出到 SQLite: archive_{user_id}_{year}.db
3. 从主存储删除 (Qdrant + Neo4j + PostgreSQL)
4. PostgreSQL 保留 memory_id + summary (归档索引)
5. 支持恢复: API 将归档记忆恢复到主存储
```

### 6.6 M5: LLM Abstraction Layer（LLM 抽象层）

```python
# src/membrain/llm/base.py

from abc import ABC, abstractmethod
from pydantic import BaseModel


class LLMAdapter(ABC):
    """LLM 适配器抽象基类"""

    @abstractmethod
    async def generate(
        self, prompt: str, system_prompt: str = "",
        temperature: float = 0.3, max_tokens: int = 2048,
        response_format: str | None = None
    ) -> str:
        pass

    @abstractmethod
    async def generate_structured(
        self, prompt: str, schema: type[BaseModel],
        system_prompt: str = "", temperature: float = 0.1,
        max_retries: int = 2
    ) -> BaseModel:
        pass

    @abstractmethod
    async def health_check(self) -> bool:
        pass


class EmbeddingAdapter(ABC):
    """Embedding 模型适配器抽象基类"""

    @abstractmethod
    async def encode_text(self, texts: list[str]) -> list[list[float]]:
        pass

    @abstractmethod
    async def encode_image(self, image_paths: list[str]) -> list[list[float]]:
        pass

    @abstractmethod
    async def encode_audio(self, audio_paths: list[str]) -> list[list[float]]:
        pass

    @abstractmethod
    def dimension(self) -> dict[str, int]:
        pass
```

### 6.7 M6: Security（安全模块）

#### 数据加密

```
方案: AES-256-GCM 透明加密

密钥层级:
    Master Key (环境变量 MEMBRAIN_MASTER_KEY)
        └── User Key (用 Master Key 加密后存入 users 表)

加密范围:
    - content_text, content_media 文件, summary
不加密:
    - embeddings (需要明文用于检索), cues, emotion, 元数据

流程:
    写入: 明文 → AES-256-GCM 加密(user_key) → 密文存入 DB
    读取: 密文 → AES-256-GCM 解密(user_key) → 明文返回
    检索: 先用 cues/embedding 检索 → 命中后解密返回内容
```

#### 隐私管理

```
遗忘: DELETE /api/v1/memories/{id}/forget
    → 删除 Qdrant 向量 + Neo4j 节点 + PostgreSQL 记录 + 媒体文件 + 归档记录 + 写审计日志

批量遗忘: DELETE /api/v1/memories/forget-by-criteria
    → 按时间/主题/实体/重要性范围批量删除

数据导出: GET /api/v1/users/{user_id}/export
    → 返回该用户所有记忆的 JSON 导出文件
```

---

## 7. API 接口设计

### 7.1 记忆管理 API

```yaml
# 写入记忆
POST /api/v1/memories
Content-Type: multipart/form-data
请求:
    text: string                    # 文本内容 (可选)
    images: file[]                  # 图片 (可选, 最多 10 张)
    audio: file                     # 音频 (可选)
    video: file                     # 视频 (可选)
    source_type: string             # 来源类型
    conversation_id: string         # 会话 ID (可选)
响应 201:
    {
        "memory_id": "uuid",
        "status": "created",
        "summary": "用户分享了在咖啡馆的怀旧经历",
        "salience": 0.75,
        "emotion": {"primary": "怀旧", "valence": 0.1, "intensity": 0.7},
        "cues_extracted": {"topics_count": 8, "entities_count": 3, "scene": "雨天独处咖啡馆"},
        "processing_time_ms": 2340
    }

# 批量写入
POST /api/v1/memories/batch
请求: {"memories": [{"text": "...", "source_type": "conversation"}, ...]}
响应 201: {"created": 2, "memory_ids": ["uuid1", "uuid2"]}

# 查询单条记忆
GET /api/v1/memories/{memory_id}
响应 200: {完整 MemoryRecord JSON, 含关联列表}

# 列表查询
GET /api/v1/memories?page=1&page_size=20&sort=created_at&order=desc
    &topic=咖啡&emotion=怀旧&min_salience=0.5
    &from_date=2024-01-01&to_date=2024-12-31
响应 200: {"total": 156, "page": 1, "memories": [...]}

# 更新记忆
PATCH /api/v1/memories/{memory_id}
请求: {"summary": "...", "salience": 0.9}

# 遗忘
DELETE /api/v1/memories/{memory_id}/forget
响应 200: {"memory_id": "uuid", "status": "forgotten", "removed_associations": 5}

# 批量遗忘
DELETE /api/v1/memories/forget-by-criteria
请求: {"before_date": "2023-01-01", "topics": ["敏感话题"], "max_salience": 0.2}
响应 200: {"forgotten_count": 42}
```

### 7.2 记忆检索 API

```yaml
# 核心检索
POST /api/v1/memories/retrieve
Content-Type: multipart/form-data
请求:
    text: string                    # 当前对话文本 (可选)
    images: file[]                  # 当前图片 (可选)
    audio: file                     # 当前音频 (可选)
    top_k: int = 5
    time_range_start: datetime      # (可选)
    time_range_end: datetime        # (可选)
    min_salience: float = 0.0
    include_archived: bool = false
    weights: json                   # 自定义通道权重 (可选)
响应 200:
    {
        "query_id": "uuid",
        "results": [
            {
                "memory": { "memory_id": "uuid", "summary": "...", "emotion": {...}, "topics": [...] },
                "final_score": 0.87,
                "scores": {"semantic": 0.82, "cue_match": 0.91, "emotion": 0.78, ...},
                "retrieval_path": ["semantic:fused=0.82", "cue:topics=['下雨','咖啡馆']", ...],
                "associations_context": [{"related_memory_id": "uuid", "relation": "...", "strength": 0.7}]
            }
        ],
        "total_candidates": 47,
        "retrieval_time_ms": 156,
        "channels_used": ["semantic", "cue", "emotion"]
    }

# 联想检索
POST /api/v1/memories/associate
请求: {"trigger": "咖啡味道", "max_depth": 3, "max_results": 10}
响应 200:
    {
        "trigger": "咖啡味道",
        "activation_chain": [
            {"memory_id": "uuid", "summary": "...", "activation": 0.85, "depth": 1, "link": "嗅觉线索匹配: 咖啡香"},
            {"memory_id": "uuid", "summary": "...", "activation": 0.51, "depth": 2, "link": "实体关联: 同一个朋友"},
            {"memory_id": "uuid", "summary": "...", "activation": 0.31, "depth": 3, "link": "情绪关联: 怀旧"}
        ]
    }
```

### 7.3 管理 API

```yaml
# 健康检查
GET /api/v1/health
响应: {"status": "healthy", "components": {"qdrant": "ok", "neo4j": "ok", "postgres": "ok", "redis": "ok"}}

# 用户数据导出
GET /api/v1/users/{user_id}/export

# 系统统计
GET /api/v1/admin/stats
响应: {"total_memories": 12450, "total_associations": 34200, "memory_by_level": {...}, ...}

# 关联图谱查询
GET /api/v1/memories/{memory_id}/graph?depth=2
响应: {"center": "memory_id", "nodes": [...], "edges": [...]}
```

---

## 8. CLI 命令行工具设计

### 8.1 设计理念

1. **命令语义化** — `membrain memory search "下雨天"` 而不是 `curl -X POST ...`
2. **输出美观可读** — 表格、树状图、颜色高亮，不是原始 JSON
3. **交互友好** — 关键操作有确认提示，危险操作有二次确认

### 8.2 命令全景

```
membrain
├── service              # 服务管理
│   ├── up               # 启动所有服务
│   ├── down             # 停止所有服务
│   ├── status           # 查看服务状态
│   ├── logs             # 查看日志
│   └── health           # 健康检查
│
├── memory               # 记忆操作
│   ├── add              # 添加记忆
│   ├── search           # 检索记忆
│   ├── associate        # 联想检索
│   ├── get              # 查看单条记忆详情
│   ├── list             # 列表浏览
│   ├── edit             # 编辑记忆
│   ├── forget           # 遗忘(删除)
│   ├── export           # 导出数据
│   └── import           # 导入数据
│
├── graph                # 关联图谱
│   ├── show             # 查看某条记忆的关联图
│   ├── discover         # 手动触发关联发现
│   ├── stats            # 图谱统计
│   └── strengthen       # 手动强化关联
│
├── brain                # 记忆系统管理
│   ├── consolidate      # 手动触发巩固
│   ├── decay            # 手动触发遗忘计算
│   ├── archive          # 手动触发归档
│   ├── stats            # 系统统计概览
│   └── config           # 查看/修改配置
│
├── llm                  # LLM 管理
│   ├── status           # 当前 LLM 连接状态
│   ├── test             # 测试 LLM 连通性
│   ├── models           # 列出可用模型
│   └── set              # 切换 LLM 配置
│
├── benchmark            # 性能基准测试
│   ├── write            # 写入性能
│   ├── search           # 检索性能
│   └── full             # 完整基准
│
├── dev                  # 开发工具
│   ├── seed             # 生成测试数据
│   ├── reset            # 重置数据库(危险)
│   ├── migrate          # 数据库迁移
│   ├── shell            # 交互式 Python Shell
│   └── api              # 启动 API 文档浏览器
│
└── config               # 配置管理
    ├── show             # 查看当前配置
    ├── set              # 设置配置项
    └── init             # 初始化配置文件
```

### 8.3 核心命令示例

#### service — 服务管理

```bash
# 启动所有服务
$ membrain service up
┌──────────────────────────────────────────┐
│         MemBrain v0.2.0 Starting...       │
├──────────────────────────────────────────┤
│  ✓ PostgreSQL 16     ████████████  Ready  │
│  ✓ Redis 7           ████████████  Ready  │
│  ✓ Qdrant 1.8        ████████████  Ready  │
│  ✓ Neo4j 5.15        ████████████  Ready  │
│  ✓ API Server        ████████████  :8000  │
│  ✓ Worker            ████████████  Ready  │
│  ✓ Beat Scheduler    ████████████  Ready  │
├──────────────────────────────────────────┤
│  All services running.                    │
│  API: http://localhost:8000               │
│  Admin: http://localhost:8000/admin       │
└──────────────────────────────────────────┘

# 查看状态
$ membrain service status
┌─────────────┬─────────┬───────────┬──────────────┐
│ Service     │ Status  │ Uptime    │ Memory       │
├─────────────┼─────────┼───────────┼──────────────┤
│ API Server  │ Running │ 2h 15m    │ 256 MB       │
│ Worker      │ Running │ 2h 15m    │ 512 MB       │
│ Beat        │ Running │ 2h 15m    │ 64 MB        │
│ PostgreSQL  │ Running │ 2h 15m    │ 128 MB       │
│ Redis       │ Running │ 2h 15m    │ 32 MB        │
│ Qdrant      │ Running │ 2h 15m    │ 256 MB       │
│ Neo4j       │ Running │ 2h 15m    │ 384 MB       │
└─────────────┴─────────┴───────────┴──────────────┘

# 健康检查
$ membrain service health
✓ API Server:    healthy (response: 12ms)
✓ PostgreSQL:    connected (pool: 5/20)
✓ Redis:         connected (memory: 18MB)
✓ Qdrant:        connected (collections: 1)
✓ Neo4j:         connected (nodes: 1,245)
✓ LLM (Ollama):  connected (model: qwen2.5:7b)
✓ Embedding:     loaded (BGE-M3, device: cpu)

# 日志
$ membrain service logs --service api --lines 50
$ membrain service logs --service worker --follow
$ membrain service logs --level error
```

#### memory — 记忆操作

```bash
# 添加记忆
$ membrain memory add "今天下雨了，在咖啡馆想起大学时光"
┌──────────────────────────────────────────┐
│  Memory Created                          │
├──────────────────────────────────────────┤
│  ID:       mem_a1b2c3d4                  │
│  Summary:  雨天咖啡馆的怀旧回忆            │
│  Emotion:  怀旧 (intensity: 0.7)         │
│  Salience: ████████░░ 0.75               │
│  Topics:   下雨, 咖啡馆, 大学, 怀旧        │
│  Scene:    雨天独处咖啡馆                  │
│  Stored:   2.3s                          │
└──────────────────────────────────────────┘

# 添加多模态记忆
$ membrain memory add --image photo.jpg "这让我想起那天"
$ membrain memory add --audio recording.wav
$ cat long_text.txt | membrain memory add --stdin

# 批量导入
$ membrain memory add --from-file conversation.json --batch

# 检索记忆
$ membrain memory search "下雨天"
┌──────────────────────────────────────────────────────────────────┐
│  Search Results (3 found in 142ms)                               │
├────┬──────────────────────┬────────┬───────────┬─────────────────┤
│ #  │ Summary              │ Score  │ Emotion   │ Date            │
├────┼──────────────────────┼────────┼───────────┼─────────────────┤
│ 1  │ 雨天咖啡馆的怀旧回忆   │ 0.87   │ 怀旧 0.7  │ 2024-03-15      │
│    │ → cue:topics=[下雨,咖啡馆] emotion:resonance=0.78            │
├────┼──────────────────────┼────────┼───────────┼─────────────────┤
│ 2  │ 和朋友讨论人生目标     │ 0.65   │ 期待 0.6  │ 2024-03-10      │
│    │ → semantic:fused=0.65                                        │
├────┼──────────────────────┼────────┼───────────┼─────────────────┤
│ 3  │ 独自散步时的思考       │ 0.58   │ 平静 0.3  │ 2024-02-28      │
│    │ → cue:scene=[独处] spreading:via_mem_a1b2c3d4                │
└────┴──────────────────────┴────────┴───────────┴─────────────────┘

# 检索选项
$ membrain memory search "工作" --top 10 --emotion 焦虑 --min-salience 0.5
$ membrain memory search "工作" --from 2024-01-01 --to 2024-06-30
$ membrain memory search --image photo.jpg
$ membrain memory search "下雨天" --format json

# 联想检索
$ membrain memory associate "咖啡味道"
┌──────────────────────────────────────────────────────────────────┐
│  Association Chain (tracing from: "咖啡味道")                     │
├──────────────────────────────────────────────────────────────────┤
│  ☕ 咖啡味道 (trigger)                                            │
│  │                                                               │
│  ├──→ [depth:1, activation:0.85]                                 │
│  │    雨天咖啡馆的怀旧回忆                                         │
│  │    link: 嗅觉线索 — 咖啡香                                      │
│  │                                                               │
│  │    ├──→ [depth:2, activation:0.51]                            │
│  │    │    和那个朋友后来的联系                                     │
│  │    │    link: 实体关联 — 同一个朋友                              │
│  │    │                                                          │
│  │    │    └──→ [depth:3, activation:0.31]                       │
│  │    │         用户说过不喜欢离别                                  │
│  │    │         link: 情绪关联 — 怀旧                              │
│  │    │                                                          │
│  │    └──→ [depth:2, activation:0.43]                            │
│  │         上次也是下雨天去的那家店                                  │
│  │         link: 场景关联 — 同一家咖啡馆                            │
│  │                                                               │
│  └──→ [depth:1, activation:0.72]                                 │
│       早上习惯喝拿铁                                               │
│       link: 主题关联 — 咖啡                                        │
└──────────────────────────────────────────────────────────────────┘

# 查看记忆详情
$ membrain memory get mem_a1b2c3d4
┌──────────────────────────────────────────────────────────────────┐
│  Memory Detail: mem_a1b2c3d4                                     │
├──────────────────────────────────────────────────────────────────┤
│  Created:    2024-03-15 14:30:22 UTC                             │
│  Source:     conversation                                        │
│  Modality:   text                                                │
│  Level:      medium_term (consolidation: 0.3)                    │
│                                                                  │
│  ── Content ────────────────────────────────────────────────     │
│  "今天下雨了，我一个人坐在咖啡馆，突然想起以前的大学时光..."        │
│                                                                  │
│  ── Summary ────────────────────────────────────────────────     │
│  雨天在咖啡馆回忆大学时光和老朋友                                   │
│                                                                  │
│  ── Emotion ────────────────────────────────────────────────     │
│  Primary: 怀旧  Secondary: 略带伤感                               │
│  Valence: +0.1  Arousal: 0.3  Intensity: ███████░░░ 0.7         │
│                                                                  │
│  ── Salience ───────────────────────────────────────────────     │
│  Score: ████████░░ 0.75  (emotion: +0.21, content: +0.15)       │
│                                                                  │
│  ── Cues ───────────────────────────────────────────────────     │
│  Topics:    下雨, 咖啡馆, 大学, 怀旧, 独处, 朋友, 青春             │
│  Entities:  [地点]宿舍楼下小店                                    │
│  Scene:     雨天独处咖啡馆，回忆大学时光                            │
│  Visual:    雨景, 咖啡馆暖色灯光                                   │
│  Auditory:  雨声, 咖啡馆背景音乐                                   │
│  Olfactory: 咖啡香 (inferred)                                    │
│                                                                  │
│  ── Associations (5) ──────────────────────────────────────      │
│  和那个朋友后来的联系          entity    0.85                      │
│  上次也是下雨天去的那家店      scene     0.78                      │
│  早上习惯喝拿铁               thematic  0.65                      │
│  用户说过不喜欢离别            emotional 0.60                      │
│  朋友搬去了另一个城市          causal    0.55                      │
│                                                                  │
│  ── Access ─────────────────────────────────────────────────     │
│  Accessed: 5 times  Last: 2024-03-20  Decay: █████████░ 0.92    │
└──────────────────────────────────────────────────────────────────┘

# 列表浏览
$ membrain memory list
$ membrain memory list --emotion 怀旧 --sort salience --order desc
$ membrain memory list --view timeline

# 编辑记忆
$ membrain memory edit mem_a1b2c3d4 --field salience --value 0.9
$ membrain memory edit mem_a1b2c3d4 --add-topic "人生感悟"

# 遗忘记忆
$ membrain memory forget mem_a1b2c3d4          # 需确认
$ membrain memory forget --before 2023-01-01 --max-salience 0.3  # 批量
$ membrain memory forget mem_a1b2c3d4 --force   # 跳过确认

# 导出/导入
$ membrain memory export --output backup.json
$ membrain memory import --input backup.json
```

#### graph — 关联图谱

```bash
# 查看关联图
$ membrain graph show mem_a1b2c3d4
┌──────────────────────────────────────────────────────────────────┐
│  Association Graph: mem_a1b2c3d4 (depth: 2)                      │
├──────────────────────────────────────────────────────────────────┤
│                    ┌─────────────────┐                           │
│                    │  雨天咖啡馆回忆   │ ← center                 │
│                    └────────┬────────┘                           │
│           ┌─────────────────┼─────────────────┐                  │
│    ┌──────▼──────┐  ┌──────▼──────┐  ┌──────▼──────┐           │
│    │ 朋友后来联系  │  │ 下雨天去那店  │  │ 不喜欢离别   │           │
│    │ entity,0.85 │  │ scene,0.78  │  │emotional,0.6│           │
│    └──────┬──────┘  └─────────────┘  └─────────────┘           │
│    ┌──────▼──────┐                                               │
│    │ 朋友搬去外地  │                                               │
│    │ causal,0.55 │                                               │
│    └─────────────┘                                               │
│  Total: 5 nodes, 5 edges                                        │
└──────────────────────────────────────────────────────────────────┘

# 图谱统计
$ membrain graph stats
# 手动触发关联发现
$ membrain graph discover
# 手动强化关联
$ membrain graph strengthen mem_a1b2c3d4 mem_e5f6g7h8 --increment 0.1
```

#### brain — 记忆系统管理

```bash
# 系统统计概览
$ membrain brain stats
┌──────────────────────────────────────────────────────────────────┐
│  MemBrain System Overview                              v0.2.0    │
├──────────────────────────────────────────────────────────────────┤
│  📊 Memories                                                     │
│    Total:       1,245                                            │
│    Short-term:  12 (1.0%)                                        │
│    Medium-term: 890 (71.5%)                                      │
│    Long-term:   305 (24.5%)                                      │
│    Archived:    38 (3.1%)                                        │
│                                                                  │
│  🔗 Associations: 3,420 (avg strength: 0.62)                     │
│  💾 Storage: PostgreSQL 45MB + Qdrant 120MB + Neo4j 85MB         │
│            + Media 2.3GB + Redis 18MB = Total 2.6GB              │
│                                                                  │
│  🧠 Emotions: 平静 25.7% | 快乐 19.7% | 怀旧 14.5% | 焦虑 12.0% │
│  📈 7-day: +23 created, 156 retrieved, 5 forgotten              │
│  ⏰ Last: Consolidation 12h ago | Decay 11h ago                  │
└──────────────────────────────────────────────────────────────────┘

# 手动触发巩固/遗忘/归档
$ membrain brain consolidate
$ membrain brain decay
$ membrain brain archive

# 查看/修改配置
$ membrain brain config show
$ membrain brain config set retrieval.weights.semantic 0.30
```

#### llm — LLM 管理

```bash
$ membrain llm status
$ membrain llm test
$ membrain llm models
$ membrain llm set --provider ollama --model qwen2.5:14b
```

#### benchmark — 性能基准

```bash
$ membrain benchmark full
┌──────────────────────────────────────────────────────────────────┐
│  Benchmark Results                                  CPU Mode     │
├──────────────────────────────────────────────────────────────────┤
│  📝 Write                                                        │
│    Text encoding:    142ms  ✓ (target: <200ms)                   │
│    Cue extraction:   1.8s   ✓ (target: <3s)                      │
│    Total pipeline:   2.1s   ✓ (target: <5s)                      │
│  🔍 Search                                                       │
│    Semantic channel: 28ms   ✓ (target: <50ms)                    │
│    Cue channel:      45ms   ✓ (target: <100ms)                   │
│    Spreading activ.: 120ms  ✓ (target: <200ms)                   │
│    Total retrieval:  185ms  ✓ (target: <500ms)                   │
│  📊 Scale (36,500 memories)                                      │
│    Search p95:       320ms  ✓ | Memory: 3.2GB ✓                  │
│  Overall: ALL TARGETS MET ✓                                     │
└──────────────────────────────────────────────────────────────────┘
```

#### dev — 开发工具

```bash
$ membrain seed --count 100              # 生成测试数据
$ membrain seed --count 36500 --years 10 # 10年规模数据
$ membrain dev shell                     # 交互式 Python Shell
$ membrain dev reset                     # 重置数据库 (危险)
$ membrain dev migrate                   # 数据库迁移
$ membrain dev api                       # 打开 API 文档
```

#### config — 配置管理

```bash
$ membrain config init                   # 初始化配置文件
$ membrain config show                   # 查看配置
$ membrain config set llm.model qwen2.5:14b
```

### 8.4 Tab 补全

```bash
$ membrain --install-completion bash   # Bash
$ membrain --install-completion zsh    # Zsh
$ membrain --install-completion fish   # Fish
```

---

## 9. Python SDK 设计

```python
# sdk/membrain_sdk/client.py

class MemBrainClient:
    """MemBrain Python SDK"""

    def __init__(self, base_url: str, api_key: str = None):
        self.base_url = base_url.rstrip("/")
        self._http = httpx.AsyncClient(...)

    async def remember(
        self, text: str = None, images: list[str] = None,
        audio: str = None, video: str = None,
        source_type: str = "conversation", conversation_id: str = None,
    ) -> MemoryResponse:
        """存储一条记忆"""
        ...

    async def recall(
        self, query: str = None, images: list[str] = None,
        audio: str = None, top_k: int = 5, **filters
    ) -> list[ScoredMemory]:
        """检索相关记忆"""
        ...

    async def associate(self, trigger: str, max_depth: int = 3) -> list[ActivationNode]:
        """联想检索"""
        ...

    async def forget(self, memory_id: str = None, criteria: dict = None) -> ForgetResult:
        """遗忘记忆"""
        ...

    async def export(self, user_id: str) -> dict:
        """导出用户数据"""
        ...
```

**使用示例：**

```python
client = MemBrainClient("http://localhost:8000")

# 存储记忆
await client.remember(text="今天下雨了，一个人在咖啡馆想起大学时光")

# 检索记忆
memories = await client.recall(query="看到一张下雨的照片", top_k=3)
for mem in memories:
    print(f"[{mem.final_score:.2f}] {mem.memory.summary}")
    print(f"  想起原因: {mem.retrieval_path}")

# 联想检索
chain = await client.associate("咖啡味道")
for node in chain:
    print(f"  {'  ' * node.depth}→ [{node.activation:.2f}] {node.summary}")
```

---

## 10. 开发阶段规划

### 总览

```
Phase 1: 基础骨架          ████░░░░░░░░░░░░░░░░░░░░  第 1-2 周
Phase 2: 记忆管线          ░░░░████░░░░░░░░░░░░░░░░  第 3-4 周
Phase 3: 检索引擎          ░░░░░░░░████░░░░░░░░░░░░  第 5-6 周
Phase 4: 关联网络          ░░░░░░░░░░░░██░░░░░░░░░░  第 7 周
Phase 5: 巩固与遗忘        ░░░░░░░░░░░░░░██░░░░░░░░  第 8 周
Phase 6: 多模态扩展        ░░░░░░░░░░░░░░░░██░░░░░░  第 9-10 周
Phase 7: 安全与隐私        ░░░░░░░░░░░░░░░░░░█░░░░░  第 11 周
Phase 8: CLI + SDK + 管理后台  ░░░░░░░░░░░░░░░░░░░█░░░  第 12 周
Phase 9: 测试与优化        ░░░░░░░░░░░░░░░░░░░░██░░  第 13-14 周
Phase 10: 文档与发布       ░░░░░░░░░░░░░░░░░░░░░░░█  第 15 周
```

---

### Phase 1: 基础骨架（第 1-2 周）

**目标**: 搭建项目骨架、基础设施、配置系统，跑通 "Hello World"

**任务清单**:

```
P1.1 项目初始化
    ├── 创建项目结构 (按 4.6 目录结构)
    ├── pyproject.toml 配置 (依赖管理)
    ├── Docker Compose 配置 (Qdrant + Neo4j + PostgreSQL + Redis)
    ├── .env.example 环境变量模板
    ├── Makefile (dev, test, build, up, down 命令)
    ├── Git 初始化 + .gitignore + README.md
    └── GitHub Actions: lint + test

P1.2 配置系统
    ├── Pydantic Settings 配置模型
    ├── config/default.yaml 默认配置
    ├── config/cpu.yaml + config/gpu.yaml
    ├── LLM 配置 (provider/model/base_url/api_key)
    ├── Embedding 配置
    ├── 存储配置 (各组件连接信息)
    └── 配置热加载支持

P1.3 数据模型定义
    ├── 所有 Pydantic 模型 (按 5.1 节)
    ├── 枚举类型
    └── 模型单元测试

P1.4 存储层抽象 + 实现
    ├── 存储抽象基类
    ├── PostgreSQL 实现 (SQLAlchemy + Alembic)
    ├── 数据库迁移脚本 (按 5.2 节表结构)
    ├── Redis 缓存实现
    ├── Qdrant 连接 + 集合创建
    ├── Neo4j 连接 + 约束创建
    └── 存储层集成测试

P1.5 LLM 抽象层
    ├── LLM 适配器基类 + Ollama 适配器 + OpenAI 兼容适配器
    ├── llama.cpp 适配器 (可选)
    ├── Embedding 适配器基类 + BGE-M3 本地编码 (ONNX Runtime)
    └── LLM 层单元测试 (mock)

P1.6 FastAPI 应用骨架
    ├── main.py 应用入口
    ├── 依赖注入配置
    ├── 健康检查端点
    ├── 错误处理 + CORS + 请求日志中间件
    └── OpenAPI 文档配置
```

**交付物**:
- Docker Compose 一键启动所有基础设施
- FastAPI 服务可启动，健康检查通过
- 所有数据模型定义完成并通过测试
- 存储层 CRUD 操作通过集成测试

**验收标准**:
```bash
make up && make test
curl http://localhost:8000/api/v1/health  # → {"status": "healthy"}
```

---

### Phase 2: 记忆管线（第 3-4 周）

**目标**: 实现完整的记忆写入流程 — 从原始输入到结构化存储

**任务清单**:

```
P2.1 文本 Embedding 编码器
    ├── BGE-M3 ONNX 模型加载与推理
    ├── 批量编码支持
    ├── 编码结果缓存
    └── 性能测试 (CPU < 200ms)

P2.2 线索提取器 + 情绪分析器
    ├── Prompt 模板设计 (附录 A, B)
    ├── LLM 结构化输出调用
    ├── Pydantic 验证 + 重试逻辑
    ├── 失败降级策略
    └── 单元测试

P2.3 重要性评估器
    ├── 规则引擎实现
    ├── 可配置权重
    └── 单元测试

P2.4 记忆管线编排
    ├── 串联: 编码 → 线索 → 情绪 → 重要性
    ├── 记忆价值判断
    ├── MemoryRecord 组装 + 写入存储层
    ├── 错误处理 + 事务管理
    └── 集成测试

P2.5 实时关联建立
    ├── 时间关联 + 语义关联 + 实体关联
    ├── 写入 Neo4j + PostgreSQL
    └── 集成测试

P2.6 Memory API 端点
    ├── POST /api/v1/memories (单条 + 批量)
    ├── GET /api/v1/memories/{id} + 列表
    ├── PATCH /api/v1/memories/{id}
    └── API 集成测试
```

**交付物**:
- 完整的记忆写入管线可工作
- API 端点可用

**验收标准**:
```bash
curl -X POST http://localhost:8000/api/v1/memories \
  -F "text=今天下雨了，在咖啡馆想起大学时光" \
  -F "source_type=conversation"
# 响应包含: memory_id, summary, salience, emotion, cues
```

---

### Phase 3: 检索引擎（第 5-6 周）

**目标**: 实现三通道检索 + 激活扩散 + 融合排序

**任务清单**:

```
P3.1 语义检索通道 (Qdrant)
P3.2 线索匹配通道 (PostgreSQL + Neo4j)
P3.3 情绪共振通道 (PostgreSQL)
P3.4 激活扩散引擎 (Neo4j)
P3.5 融合排序器
P3.6 检索管线编排 (并行三通道 → 扩散 → 排序 → 日志)
P3.7 检索 API 端点 (retrieve + associate)
P3.8 端到端验证 (50+ 条测试数据，验证 "闻到咖啡味想起事情" 场景)
```

**交付物**:
- 三通道检索 + 融合排序完整可用
- 激活扩散可触发跳跃式联想

**验收标准**:
```bash
# 存入多条相关记忆后
curl -X POST http://localhost:8000/api/v1/memories/retrieve \
  -F "text=看到一张下雨的照片" -F "top_k=3"
# 返回包含 "咖啡馆" 相关记忆
```

---

### Phase 4: 关联网络（第 7 周）

**目标**: 完善关联发现、强化机制

```
P4.1 关联发现引擎 (Celery 异步任务: LLM 分析新记忆对)
P4.2 关联强化机制 (检索日志共现分析)
P4.3 关联管理 API (图谱查询 + 手动操作)
```

---

### Phase 5: 巩固与遗忘（第 8 周）

**目标**: 实现记忆的生命周期管理

```
P5.1 Celery Worker + Beat 搭建
P5.2 巩固引擎 (巩固等级提升 + 层级迁移 + 关联强化)
P5.3 遗忘引擎 (时间衰减 + 情绪/重要性调制)
P5.4 归档引擎 (SQLite 冷存储 + 恢复机制)
P5.5 遗忘 API (单条 + 批量 + 按条件)
```

---

### Phase 6: 多模态扩展（第 9-10 周）

**目标**: 支持图片、音频、视频的记忆与跨模态检索

```
P6.1 图像编码器 (SigLIP ONNX + 图像描述 LLaVA)
P6.2 音频编码器 (CLAP + faster-whisper 转写)
P6.3 视频处理 (PySceneDetect 关键帧 + 逐帧编码)
P6.4 多模态融合 (加权融合 + 降级策略)
P6.5 感官线索提取增强 (从图像/音频提取视觉/听觉线索)
P6.6 跨模态检索验证 ("图片 → 文本记忆" / "音频 → 图片记忆")
```

**验收标准**:
```bash
curl -X POST .../memories -F "images=@coffee.jpg" -F "text=这让我想起那天"
curl -X POST .../memories/retrieve -F "text=下雨天的回忆"
# 通过视觉线索匹配到照片记忆
```

---

### Phase 7: 安全与隐私（第 11 周）

```
P7.1 AES-256-GCM 数据加密 (主密钥 → 用户密钥 → 透明加解密)
P7.2 API 认证 (API Key + Bearer Token)
P7.3 隐私管理 (数据导出 + 彻底删除 + 审计日志)
```

---

### Phase 8: CLI + SDK + 管理后台（第 12 周）

```
P8.1 Python SDK
    ├── MemBrainClient (异步 + 同步)
    ├── 错误处理 + 重试
    └── SDK 单元测试

P8.2 CLI 工具
    ├── Typer + Rich 框架搭建
    ├── service 命令组 (up/down/status/logs/health)
    ├── memory 命令组 (add/search/associate/get/list/edit/forget/export/import)
    ├── graph 命令组 (show/discover/stats/strengthen)
    ├── brain 命令组 (consolidate/decay/archive/stats/config)
    ├── llm 命令组 (status/test/models/set)
    ├── benchmark 命令组 (write/search/full)
    ├── dev 命令组 (seed/reset/migrate/shell/api)
    ├── config 命令组 (show/set/init)
    ├── 输出格式化 (表格/树状图/时间线/统计面板)
    ├── 交互式确认 + JSON 输出模式
    ├── Tab 补全 (Bash/Zsh/Fish)
    └── CLI 集成测试

P8.3 管理后台 (Web UI)
    ├── Vue 3 + Vite 项目搭建
    ├── 记忆列表/详情/图谱可视化/时间线/设置
    └── 打包为 FastAPI 静态文件
```

---

### Phase 9: 测试与优化（第 13-14 周）

```
P9.1 单元测试补全 (覆盖率 ≥ 80%)
P9.2 集成测试 (端到端生命周期 + 多模态 + 巩固遗忘)
P9.3 性能测试 (写入 < 5s, 检索 < 500ms)
P9.4 10 年规模验证 (36,500 条记忆, 100,000+ 关联边)
P9.5 LLM Prompt 优化 (A/B 测试, 迭代附录中的 Prompt)
P9.6 Bug 修复 + 代码审查 + Docstring 补全
```

---

### Phase 10: 文档与发布（第 15 周）

```
P10.1 文档 (README + 架构 + 部署 + 配置 + API + CLI + FAQ + CHANGELOG)
P10.2 发布 (Docker 镜像 + PyPI SDK + GitHub Release + Apache 2.0)
P10.3 演示 (Demo 视频 + 5分钟上手教程 + 示例 Agent 项目)
```

---

## 11. 测试策略

### 11.1 测试金字塔

```
                    ┌────────┐
                    │  E2E   │  5 个核心场景
                    ├────────┤
                ┌───┤ 集成测试 ├───┐   20+ 个
            ┌───┤   ├────────┤   ├───┐
            │   │   │ 单元测试 │   │   │  100+ 个
            │   │   ├────────┤   │   │
            │   │   │ 性能测试 │   │   │  10+ 个
            └───┤   └────────┘   ├───┘
                └────────────────┘
```

### 11.2 核心测试场景

| 场景 | 描述 |
|------|------|
| 基础生命周期 | 写入 → 检索 → 更新 → 遗忘 → 验证不可检索 |
| 关联联想 | 写入 A(咖啡馆对话) + B(同一朋友对话) → 用 "咖啡" 检索 → 同时召回 A 和 B |
| 跨模态检索 | 写入图片记忆 → 用文本检索 → 命中图片记忆 |
| 巩固与遗忘 | 低重要性记忆 30 天后衰减 vs 高情绪记忆 30 天后保留 |
| 10 年规模 | 导入 36,500 条记忆 → 检索延迟 < 500ms → 巩固/遗忘正常运行 |

---

## 12. 部署方案

### 12.1 Docker Compose 部署

```yaml
# docker-compose.yml
version: "3.9"

services:
  api:
    build: .
    ports: ["8000:8000"]
    env_file: .env
    volumes:
      - ./config:/app/config
      - ./data/media:/app/data/media
    depends_on: [postgres, redis, qdrant, neo4j]
    restart: unless-stopped

  worker:
    build: .
    command: celery -A membrain.workers.celery_app worker -l info -c 2
    env_file: .env
    volumes:
      - ./config:/app/config
      - ./data/media:/app/data/media
    depends_on: [postgres, redis, qdrant, neo4j]
    restart: unless-stopped

  beat:
    build: .
    command: celery -A membrain.workers.celery_app beat -l info
    env_file: .env
    depends_on: [redis]
    restart: unless-stopped

  postgres:
    image: postgres:16-alpine
    environment:
      POSTGRES_DB: membrain
      POSTGRES_USER: membrain
      POSTGRES_PASSWORD: ${POSTGRES_PASSWORD}
    volumes: ["./data/postgres:/var/lib/postgresql/data"]
    ports: ["5432:5432"]
    restart: unless-stopped

  redis:
    image: redis:7-alpine
    command: redis-server --requirepass ${REDIS_PASSWORD}
    volumes: ["./data/redis:/data"]
    ports: ["6379:6379"]
    restart: unless-stopped

  qdrant:
    image: qdrant/qdrant:v1.8.0
    volumes: ["./data/qdrant:/qdrant/storage"]
    ports: ["6333:6333", "6334:6334"]
    restart: unless-stopped

  neo4j:
    image: neo4j:5.15-community
    environment:
      NEO4J_AUTH: neo4j/${NEO4J_PASSWORD}
      NEO4J_PLUGINS: '[]'
    volumes:
      - ./data/neo4j/data:/data
      - ./data/neo4j/logs:/logs
    ports: ["7474:7474", "7687:7687"]
    restart: unless-stopped
```

### 12.2 硬件需求

| 配置 | CPU | 内存 | 存储 | GPU | 适用场景 |
|------|-----|------|------|-----|---------|
| 最低 | 4 核 | 8 GB | 50 GB SSD | 无 | 开发/测试 |
| 推荐 | 8 核 | 16 GB | 200 GB SSD | 无 | 个人日常使用 |
| 加速 | 8 核 | 32 GB | 500 GB SSD | RTX 3060 12GB | 快速推理 |

### 12.3 存储预估（单用户 10 年）

| 数据类型 | 估算量 | 存储空间 |
|----------|--------|---------|
| 文本记忆 (36,500 条 + embedding) | ~550 MB | PostgreSQL + Qdrant |
| 关联边 (100,000 条) | ~50 MB | Neo4j |
| 图片 (7,300 张) | ~15 GB | 本地文件 |
| 音频 (1,000 段) | ~2 GB | 本地文件 |
| 视频 (100 段) | ~5 GB | 本地文件 |
| 归档数据 | ~1 GB | SQLite |
| **总计** | | **~25 GB** |

---

## 13. 性能要求与容量规划

### 13.1 延迟要求

| 操作 | 目标延迟 | 测量方式 |
|------|---------|---------|
| 记忆写入 (含 LLM) | < 5s (P95) | 端到端 |
| 记忆检索 | < 500ms (P95) | 端到端 |
| 语义检索 (单通道) | < 50ms | Qdrant 查询 |
| 线索匹配 (单通道) | < 100ms | PostgreSQL 查询 |
| 激活扩散 | < 200ms | Neo4j 查询 |
| 融合排序 | < 20ms | 纯计算 |
| LLM 线索提取 | < 3s | 7B 模型 CPU |
| 联想检索 | < 1s | 端到端 |

### 13.2 容量规划

| 指标 | 单用户 10 年 |
|------|-------------|
| 记忆记录数 | ~36,500 |
| 关联边数 | ~100,000 - 200,000 |
| Qdrant 向量数 | ~36,500 |
| Neo4j 节点数 | ~36,500 |
| Redis 缓存 | ~100 MB |

---

## 14. 安全与隐私

### 14.1 威胁模型

| 威胁 | 风险等级 | 缓解措施 |
|------|---------|---------|
| 数据泄露 (磁盘) | 高 | AES-256-GCM 透明加密 |
| 数据泄露 (传输) | 高 | TLS (HTTPS) |
| 未授权访问 | 高 | API Key + Bearer Token |
| LLM 提示注入 | 中 | 输入清洗 + 输出验证 |
| 存储层注入 | 中 | 参数化查询 + ORM |
| 密钥泄露 | 高 | 环境变量 + 密钥轮换 |

### 14.2 隐私设计

- **数据所有权**: 用户数据完全由用户控制
- **加密存储**: 敏感内容 AES-256 加密
- **遗忘权**: 支持彻底删除特定记忆或按条件批量删除
- **数据导出**: 支持完整数据 JSON 导出
- **本地优先**: 默认所有数据存储在用户本地/自托管服务器
- **审计日志**: 所有数据操作有审计记录

---

## 15. 开源运营

### 15.1 开源协议

**Apache License 2.0** — 允许商业使用、修改、分发，要求保留版权声明。

### 15.2 社区文件

```
README.md / CONTRIBUTING.md / CODE_OF_CONDUCT.md / CHANGELOG.md / SECURITY.md
.github/ISSUE_TEMPLATE/bug_report.md
.github/ISSUE_TEMPLATE/feature_request.md
.github/PULL_REQUEST_TEMPLATE.md
```

### 15.3 版本策略

| 版本 | 内容 |
|------|------|
| v0.1.0 | Phase 1-3 完成 (基础记忆 + 检索) |
| v0.2.0 | Phase 4-5 完成 (关联网络 + 巩固遗忘) |
| v0.3.0 | Phase 6 完成 (多模态) |
| v1.0.0 | Phase 7-10 全部完成 |

---

## 16. 风险评估与应对

| 风险 | 可能性 | 影响 | 应对策略 |
|------|--------|------|---------|
| LLM 线索提取质量不稳定 | 高 | 高 | 多次重试 + 降级到基础提取 + Prompt 持续优化 |
| CPU 推理速度过慢 | 中 | 高 | ONNX 量化 + 可选 GPU 加速 + 异步处理 |
| 向量检索在大规模下退化 | 低 | 中 | Qdrant 分片 + 定期重建索引 |
| Neo4j 社区版性能瓶颈 | 低 | 中 | 限制单用户规模 + 考虑替代方案 (NetworkX) |
| 多模态融合质量不足 | 中 | 中 | Phase 5 可选训练专用融合层 |
| 用户数据安全事件 | 低 | 极高 | 加密 + 最小权限 + 审计 |
| Embedding 模型更新导致不兼容 | 低 | 高 | 版本化 embedding + 支持重新编码迁移 |

---

## 附录

### 附录 A: 线索提取 Prompt 模板

```
你是一个专业的记忆分析助手。请从以下记忆内容中提取关联线索。
这些线索将用于未来的记忆检索和联想，因此请尽可能丰富和准确。

【记忆内容】
文本: {text}
{image_section}
{audio_section}

请以严格的 JSON 格式输出以下字段:

1. "topics": 字符串数组, 5-10 个主题标签, 从具体到抽象
   例: ["下雨", "咖啡馆", "大学回忆", "怀旧", "独处", "人生感悟"]

2. "entities": 对象数组, 每个包含 "name" 和 "entity_type"(人物/地点/组织/事件/作品/其他)
   例: [{"name": "星巴克", "entity_type": "地点"}]

3. "scene": 字符串, 一句话描述场景/情境

4. "sensory": 对象, 包含:
   - "visual": 字符串数组, 视觉线索 (颜色、光线、空间、物体)
   - "auditory": 字符串数组, 听觉线索 (或可能的声音)
   - "olfactory": 字符串数组, 可能的嗅觉线索 (从上下文推断)
   - "mood_visual": 字符串, 整体视觉氛围

5. "emotion_tags": 字符串数组, 2-5 个情绪标签

6. "cause": 字符串或 null, 可能的前因
7. "consequence": 字符串或 null, 可能的后果
8. "temporal_marker": 字符串或 null, 时间标记

只输出 JSON, 不要输出其他内容。
```

### 附录 B: 情绪分析 Prompt 模板

```
分析以下内容的情绪状态。

【内容】
文本: {text}
情绪线索: {emotion_tags_from_cues}

请以严格的 JSON 格式输出:

{
  "primary": "主情绪 (快乐/悲伤/愤怒/恐惧/惊讶/厌恶/信任/期待/怀旧/焦虑/平静/感激/敬畏/尴尬)",
  "secondary": "次情绪或 null",
  "valence": -1.0(极度消极) 到 1.0(极度积极),
  "arousal": 0.0(完全平静) 到 1.0(极度激动),
  "intensity": 0.0(情绪很淡) 到 1.0(情绪非常强烈)
}

只输出 JSON。
```

### 附录 C: 关联分析 Prompt 模板

```
分析以下两条记忆之间是否存在关联关系。

【记忆 A】
摘要: {memory_a.summary}
时间: {memory_a.created_at}
主题: {memory_a.cues.topics}
情绪: {memory_a.emotion.primary}

【记忆 B】
摘要: {memory_b.summary}
时间: {memory_b.created_at}
主题: {memory_b.cues.topics}
情绪: {memory_b.emotion.primary}

请以 JSON 格式输出:
{
  "has_relation": true/false,
  "relation_type": "temporal|causal|emotional|thematic|entity_shared|scene_shared|sensory|contrastive",
  "confidence": 0.0~1.0,
  "description": "一句话描述关系",
  "shared_cues": ["共享的线索"]
}

如果没有明显关联, has_relation 设为 false。只输出 JSON。
```

### 附录 D: 记忆价值判断 Prompt 模板

```
判断以下内容是否值得长期记忆。

值得记忆: 重要的个人事件/决定/情感体验、用户偏好/观点/需求、有具体人物/地点/时间的经历、情绪强烈的内容
不值得记忆: 日常寒暄、纯技术性代码/公式（除非用户明确要求）、重复已知信息

【内容】
{text}

以 JSON 输出:
{
  "worth_remembering": true/false,
  "reason": "简要说明原因",
  "suggested_salience": 0.0~1.0
}

只输出 JSON。
```

---

**文档结束**

> 本规划书为 MemBrain 项目的完整技术规划，可直接作为 AI Agent 的开发指导文档使用。按 Phase 顺序推进，每个 Phase 完成后再进入下一个。LLM Prompt（附录 A-D）需持续迭代优化。每个 Phase 结束时运行完整回归测试。