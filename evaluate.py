"""
文章添削エージェント評価スクリプト

Azure AI Foundry の evaluate() 関数を使用してバッチ評価を実行します。
評価結果は results/ ディレクトリに JSON 形式で保存されます。
"""

import os
import json
import logging
from pathlib import Path

from dotenv import load_dotenv
from azure.ai.evaluation import evaluate

from writing_evaluator import WritingQualityEvaluator

# ─────────────────────────────────────────────
# 環境変数の読み込み
# ─────────────────────────────────────────────
load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger(__name__)


def build_model_config() -> dict:
    """環境変数から Azure OpenAI 接続設定を構築する"""
    required_vars = [
        "AZURE_OPENAI_ENDPOINT",
        "AZURE_OPENAI_API_KEY",
        "AZURE_OPENAI_DEPLOYMENT",
    ]
    missing = [v for v in required_vars if not os.environ.get(v)]
    if missing:
        raise EnvironmentError(
            f"必須の環境変数が設定されていません: {', '.join(missing)}\n"
            ".env.example を参考に .env ファイルを作成してください。"
        )

    return {
        "azure_endpoint": os.environ["AZURE_OPENAI_ENDPOINT"],
        "api_key": os.environ["AZURE_OPENAI_API_KEY"],
        "azure_deployment": os.environ["AZURE_OPENAI_DEPLOYMENT"],
        "api_version": os.environ.get("AZURE_OPENAI_API_VERSION", "2024-08-01-preview"),
    }


def build_azure_ai_project() -> dict | None:
    """
    Azure AI Project の接続情報を構築する（省略可）
    設定されている場合、評価結果を Foundry ポータルにアップロードします。
    """
    sub = os.environ.get("AZURE_SUBSCRIPTION_ID")
    rg = os.environ.get("AZURE_RESOURCE_GROUP")
    project = os.environ.get("AZURE_PROJECT_NAME")

    if all([sub, rg, project]):
        return {
            "subscription_id": sub,
            "resource_group_name": rg,
            "project_name": project,
        }

    logger.warning(
        "Azure AI Project の環境変数が未設定のため、Foundry へのアップロードをスキップします。"
        "（AZURE_SUBSCRIPTION_ID / AZURE_RESOURCE_GROUP / AZURE_PROJECT_NAME）"
    )
    return None


def run_single_evaluation(
    evaluator: WritingQualityEvaluator,
    original_text: str,
    edited_text: str,
) -> dict:
    """
    1 件のサンプルを評価する（動作確認用）

    Args:
        evaluator:     初期化済みの WritingQualityEvaluator
        original_text: 添削前の原文
        edited_text:   添削後の文章

    Returns:
        評価結果の辞書
    """
    logger.info("単体評価を実行します...")
    result = evaluator(original_text=original_text, edited_text=edited_text)
    return result


def run_batch_evaluation(
    evaluator: WritingQualityEvaluator,
    data_path: str,
    output_path: str,
    azure_ai_project: dict | None = None,
) -> dict:
    """
    JSONL データセットに対してバッチ評価を実行する

    Args:
        evaluator:        初期化済みの WritingQualityEvaluator
        data_path:        評価データセット (.jsonl) のパス
        output_path:      評価結果の出力先パス
        azure_ai_project: Foundry プロジェクト設定（省略可）

    Returns:
        evaluate() の戻り値（metrics, rows 等を含む辞書）
    """
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    logger.info("バッチ評価を開始します: data=%s", data_path)

    results = evaluate(
        data=data_path,
        evaluators={
            "writing_quality": evaluator,
        },
        evaluator_config={
            "writing_quality": {
                "column_mapping": {
                    "original_text": "${data.original_text}",
                    "edited_text": "${data.edited_text}",
                }
            }
        },
        azure_ai_project=azure_ai_project,
        output_path=output_path,
    )

    return results


def print_results_summary(results: dict) -> None:
    """評価結果のサマリーをコンソールに出力する"""
    print("\n" + "=" * 60)
    print("  評価結果サマリー")
    print("=" * 60)

    metrics = results.get("metrics", {})
    if not metrics:
        print("  メトリクスが見つかりませんでした。")
        return

    label_map = {
        "writing_quality.text_structure":             "文章構成力         ",
        "writing_quality.expressiveness":             "表現力             ",
        "writing_quality.grammatical_accuracy":       "文法・語法の正確性  ",
        "writing_quality.clarity_conciseness":        "明確性・簡潔性      ",
        "writing_quality.consistency":                "一貫性             ",
        "writing_quality.readability":                "読みやすさ          ",
        "writing_quality.vocabulary_appropriateness": "語彙の適切さ        ",
        "writing_quality.logical_coherence":          "論理的整合性        ",
        "writing_quality.purpose_alignment":          "目的適合性          ",
        "writing_quality.originality_creativity":     "独自性・創造性      ",
    }

    total_avg = 0.0
    count = 0
    for key, label in label_map.items():
        value = metrics.get(key)
        if value is not None:
            avg = float(value)
            print(f"  {label}: {avg:.2f} / 10")
            total_avg += avg
            count += 1

    if count > 0:
        print("-" * 60)
        print(f"  全項目平均スコア            : {total_avg / count:.2f} / 10")
        print(f"  全項目合計（平均）           : {total_avg:.2f} / {count * 10}")

    print("=" * 60 + "\n")


def main():
    # 設定の構築
    model_config = build_model_config()
    azure_ai_project = build_azure_ai_project()

    # エバリュエーターの初期化
    logger.info("WritingQualityEvaluator を初期化します...")
    evaluator = WritingQualityEvaluator(model_config=model_config)

    # ── 単体評価（動作確認） ──────────────────────────
    sample_original = (
        "私は昨日、会社のミーティングに参加しました。"
        "ミーティングではいろいろなことを話し合いました。"
        "私はプロジェクトについて報告しました。"
        "皆さんはとても真剣に聞いていました。"
        "ミーティングは2時間かかりました。"
    )
    sample_edited = (
        "昨日、社内ミーティングに参加しました。"
        "会議では複数の議題について活発な議論が行われ、"
        "私はプロジェクトの進捗状況を報告しました。"
        "参加者全員が真剣な姿勢で臨んでおり、"
        "約2時間にわたる充実した会議となりました。"
    )

    print("\n【単体評価サンプル】")
    single_result = run_single_evaluation(evaluator, sample_original, sample_edited)
    print(json.dumps(single_result, ensure_ascii=False, indent=2))

    # ── バッチ評価 ────────────────────────────────────
    data_path = os.path.join(os.path.dirname(__file__), "sample_data.jsonl")
    output_path = os.path.join(os.path.dirname(__file__), "results", "evaluation_results.json")

    if not os.path.exists(data_path):
        logger.warning("sample_data.jsonl が見つかりません。バッチ評価をスキップします。")
        return

    batch_results = run_batch_evaluation(
        evaluator=evaluator,
        data_path=data_path,
        output_path=output_path,
        azure_ai_project=azure_ai_project,
    )

    print_results_summary(batch_results)
    logger.info("評価結果を保存しました: %s", output_path)


if __name__ == "__main__":
    main()
