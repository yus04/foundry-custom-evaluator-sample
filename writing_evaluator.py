"""
文章添削エージェント用カスタムエバリュエーター

Azure AI Foundry の Prompt-based Custom Evaluator として動作します。
Prompty テンプレートを使用して LLM-as-a-judge による品質評価を行います。
"""

import os
import re
import json
import logging
from typing import TypedDict

logger = logging.getLogger(__name__)


class WritingQualityResult(TypedDict):
    text_structure: int             # 文章構成力
    expressiveness: int             # 表現力
    grammatical_accuracy: int       # 文法・語法の正確性
    clarity_conciseness: int        # 明確性・簡潔性
    consistency: int                # 一貫性
    readability: int                # 読みやすさ
    vocabulary_appropriateness: int # 語彙の適切さ
    logical_coherence: int          # 論理的整合性
    purpose_alignment: int          # 目的適合性
    originality_creativity: int     # 独自性・創造性
    total_score: int
    average_score: float
    evaluation_summary: str


SCORE_KEYS = [
    "text_structure",
    "expressiveness",
    "grammatical_accuracy",
    "clarity_conciseness",
    "consistency",
    "readability",
    "vocabulary_appropriateness",
    "logical_coherence",
    "purpose_alignment",
    "originality_creativity",
]


class WritingQualityEvaluator:
    """
    文章添削エージェント用カスタムエバリュエーター

    添削前の原文と添削後の文章を受け取り、10の観点でそれぞれ 0〜10 点で評価します。
    評価には Azure OpenAI の LLM を使用します（LLM-as-a-judge）。

    使用例:
        model_config = {
            "azure_endpoint": os.environ["AZURE_OPENAI_ENDPOINT"],
            "api_key": os.environ["AZURE_OPENAI_API_KEY"],
            "azure_deployment": os.environ["AZURE_OPENAI_DEPLOYMENT"],
            "api_version": "2024-08-01-preview",
        }
        evaluator = WritingQualityEvaluator(model_config=model_config)
        result = evaluator(
            original_text="添削前の原文",
            edited_text="エージェントが出力した添削後の文章",
        )
    """

    id = "writing_quality_evaluator"

    def __init__(self, model_config: dict):
        """
        Args:
            model_config: Azure OpenAI の接続設定。
                必須キー: azure_endpoint, api_key, azure_deployment, api_version
        """
        from promptflow.core import Prompty

        current_dir = os.path.dirname(os.path.abspath(__file__))
        prompty_path = os.path.join(
            current_dir, "evaluators", "writing_quality_evaluator.prompty"
        )

        if not os.path.exists(prompty_path):
            raise FileNotFoundError(f"Prompty file not found: {prompty_path}")

        self._flow = Prompty.load(
            source=prompty_path,
            model={"configuration": model_config},
        )

    def __call__(
        self,
        *,
        original_text: str,
        edited_text: str,
        **kwargs,
    ) -> WritingQualityResult:
        """
        文章品質を評価する

        Args:
            original_text: 添削前の原文
            edited_text:   添削後の文章（文章添削エージェントの出力）

        Returns:
            WritingQualityResult: 各評価項目のスコア、合計点、平均点、総合コメント
        """
        raw_result = self._flow(
            original_text=original_text,
            edited_text=edited_text,
        )
        return self._parse_result(raw_result)

    def _parse_result(self, raw_result) -> WritingQualityResult:
        """LLM の出力を解析してスコアを抽出する"""
        try:
            if isinstance(raw_result, dict):
                scores = raw_result
            elif isinstance(raw_result, str):
                # JSON ブロックを抽出（```json ... ``` や 単純な {...} に対応）
                json_match = re.search(r"\{.*\}", raw_result, re.DOTALL)
                if json_match:
                    scores = json.loads(json_match.group())
                else:
                    raise ValueError(
                        f"JSON が見つかりませんでした。LLM の応答: {raw_result}"
                    )
            else:
                raise ValueError(f"想定外の型: {type(raw_result)}")

            # スコアを検証・クランプ（0〜10 の整数に丸める）
            validated: dict = {}
            for key in SCORE_KEYS:
                raw_score = scores.get(key, 0)
                validated[key] = max(0, min(10, int(float(raw_score))))

            total = sum(validated.values())
            validated["total_score"] = total
            validated["average_score"] = round(total / len(SCORE_KEYS), 2)
            validated["evaluation_summary"] = scores.get("evaluation_summary", "")

            return validated  # type: ignore[return-value]

        except Exception as exc:
            logger.error("評価結果のパースに失敗しました: %s", exc)
            raise ValueError(f"LLM の応答を解析できませんでした: {exc}") from exc
