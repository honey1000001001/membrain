"""
MemBrain — Core Enums

Defines all enumeration types used across the system.
"""

from enum import Enum


class SourceType(str, Enum):
    """记忆来源类型"""
    CONVERSATION = "conversation"    # 对话中产生
    OBSERVATION = "observation"      # Agent 主动观察
    REFLECTION = "reflection"        # Agent 反思生成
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
