"""
eval/run_eval.py
RAGAS 评估脚本（EVAL-002）。

功能：
    1. 加载 eval/eval_dataset.json 中的评估集
    2. 对每个问题运行 RAG 系统，收集回答和检索上下文
    3. 使用 RAGAS 框架计算 Faithfulness、Answer Relevance、Context Precision、Context Recall 四项指标
    4. 输出评估报告到指定 JSON 文件

用法：
    uv run python eval/run_eval.py --output eval/reports/baseline_report.json
    uv run python eval/run_eval.py --output eval/reports/latest_report.json --subset interview
    uv run python eval/run_eval.py --compare eval/reports/baseline_report.json eval/reports/latest_report.json

参数：
    --output PATH       输出报告路径（默认：eval/reports/baseline_report.json）
    --subset DOC_TYPE   只评估指定 doc_type 的题目（可选）
    --compare A B       对比两个报告文件（EVAL-003 模式）
    --dry-run           只打印题目列表，不实际运行评估
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

# 确保项目根目录在 Python 路径中
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from dotenv import load_dotenv
load_dotenv()

from src.config import settings
from src.engine import load_query_engine


def load_eval_dataset(dataset_path: str, subset: str = None) -> list[dict]:
    """
    加载评估集，可选按 doc_type 过滤。

    Args:
        dataset_path: eval_dataset.json 路径
        subset: 可选，只加载指定 doc_type 的题目

    Returns:
        题目列表
    """
    with open(dataset_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    questions = data["questions"]

    if subset:
        questions = [q for q in questions if q["relevant_doc_type"] == subset]
        print(f"   📋 过滤 subset={subset}：{len(questions)} 题")
    else:
        # 排除知识库外问题（out_of_scope），这些问题无法用 RAGAS 评估
        in_scope = [q for q in questions if q["relevant_doc_type"] != "out_of_scope"]
        out_of_scope = [q for q in questions if q["relevant_doc_type"] == "out_of_scope"]
        print(f"   📋 评估集：{len(in_scope)} 题（已排除 {len(out_of_scope)} 题知识库外问题）")
        questions = in_scope

    return questions


def run_rag_for_question(query_engine, question: str) -> tuple[str, list[str]]:
    """
    对单个问题运行 RAG 系统，返回回答和检索上下文。

    Args:
        query_engine: 已加载的查询引擎
        question: 用户问题

    Returns:
        (answer, contexts): 回答文本和检索到的上下文列表
    """
    response = query_engine.query(question)
    answer = str(response)

    # 提取检索到的上下文
    contexts = []
    if hasattr(response, "source_nodes") and response.source_nodes:
        for node in response.source_nodes:
            contexts.append(node.node.get_content())

    return answer, contexts


def evaluate_with_ragas(
    questions: list[dict],
    query_engine,
    llm_model: str,
    api_key: str,
    api_base: str,
) -> dict:
    """
    使用 RAGAS 框架评估 RAG 系统。

    Args:
        questions: 题目列表
        query_engine: 已加载的查询引擎
        llm_model: LLM 模型名称（用于 RAGAS 评估）
        api_key: API 密钥
        api_base: API 基础 URL

    Returns:
        评估结果字典，包含各指标均值和每题明细
    """
    from ragas import evaluate
    from ragas.dataset_schema import EvaluationDataset, SingleTurnSample
    from ragas.llms import LangchainLLMWrapper
    from ragas.embeddings import LangchainEmbeddingsWrapper
    # 使用旧版指标（ragas.metrics._xxx），这些是 Metric 的实例，与 evaluate() 兼容
    # ragas.metrics.collections 的新版指标使用不同基类，与 evaluate() 不兼容
    from ragas.metrics._faithfulness import faithfulness
    from ragas.metrics._answer_relevance import answer_relevancy
    from ragas.metrics._context_precision import context_precision
    from ragas.metrics._context_recall import context_recall
    from langchain_openai import ChatOpenAI, OpenAIEmbeddings

    # 配置 RAGAS 使用的 LLM 和 Embedding（与 RAG 系统相同的 API）
    ragas_llm = LangchainLLMWrapper(
        ChatOpenAI(
            model=llm_model,
            openai_api_key=api_key,
            openai_api_base=api_base,
            temperature=0,
        )
    )
    ragas_embeddings = LangchainEmbeddingsWrapper(
        OpenAIEmbeddings(
            model=settings.EMBED_MODEL,
            openai_api_key=api_key,
            openai_api_base=api_base,
        )
    )

    # 配置指标使用的 LLM 和 Embedding
    faithfulness.llm = ragas_llm
    answer_relevancy.llm = ragas_llm
    answer_relevancy.embeddings = ragas_embeddings
    context_precision.llm = ragas_llm
    context_recall.llm = ragas_llm
    metrics = [faithfulness, answer_relevancy, context_precision, context_recall]

    # 收集每题的 RAG 输出
    print(f"\n   🔍 开始运行 RAG 系统，共 {len(questions)} 题...")
    samples = []
    per_question_results = []

    for i, q in enumerate(questions):
        question_text = q["question"]
        ground_truth = q["ground_truth"]
        print(f"   [{i+1}/{len(questions)}] {question_text[:50]}...")

        start_time = time.time()
        try:
            answer, contexts = run_rag_for_question(query_engine, question_text)
            elapsed = time.time() - start_time

            sample = SingleTurnSample(
                user_input=question_text,
                retrieved_contexts=contexts if contexts else [""],
                response=answer,
                reference=ground_truth,
            )
            samples.append(sample)
            per_question_results.append({
                "id": q["id"],
                "question": question_text,
                "answer": answer,
                "contexts_count": len(contexts),
                "elapsed_seconds": round(elapsed, 2),
                "relevant_doc_type": q["relevant_doc_type"],
                "difficulty": q["difficulty"],
                "status": "success",
            })
            print(f"      ✅ 耗时 {elapsed:.1f}s，检索到 {len(contexts)} 个上下文")

        except Exception as e:
            elapsed = time.time() - start_time
            print(f"      ❌ 失败：{str(e)[:100]}")
            per_question_results.append({
                "id": q["id"],
                "question": question_text,
                "answer": "",
                "contexts_count": 0,
                "elapsed_seconds": round(elapsed, 2),
                "relevant_doc_type": q["relevant_doc_type"],
                "difficulty": q["difficulty"],
                "status": "error",
                "error": str(e),
            })
            # 添加空样本占位（避免索引错位）
            samples.append(SingleTurnSample(
                user_input=question_text,
                retrieved_contexts=[""],
                response="",
                reference=ground_truth,
            ))

    # 运行 RAGAS 评估
    print(f"\n   📊 运行 RAGAS 评估（4 项指标）...")
    dataset = EvaluationDataset(samples=samples)

    try:
        result = evaluate(
            dataset=dataset,
            metrics=metrics,
        )
        scores_df = result.to_pandas()

        # 提取各指标均值
        metric_means = {}
        metric_names = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]
        for metric_name in metric_names:
            if metric_name in scores_df.columns:
                mean_val = float(scores_df[metric_name].mean())
                metric_means[metric_name] = round(mean_val, 4)
            else:
                metric_means[metric_name] = None

        # 将每题的 RAGAS 分数合并到 per_question_results
        for i, row in scores_df.iterrows():
            if i < len(per_question_results):
                for metric_name in metric_names:
                    if metric_name in row:
                        per_question_results[i][metric_name] = round(float(row[metric_name]), 4) if row[metric_name] is not None else None

    except Exception as e:
        print(f"   ⚠️  RAGAS 评估失败：{e}")
        metric_means = {m: None for m in ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]}

    return {
        "metric_means": metric_means,
        "per_question_results": per_question_results,
    }


def generate_report(
    eval_results: dict,
    questions: list[dict],
    output_path: str,
    subset: str = None,
) -> dict:
    """
    生成评估报告并保存到 JSON 文件。

    Args:
        eval_results: evaluate_with_ragas 的返回值
        questions: 题目列表
        output_path: 输出路径
        subset: 过滤的 doc_type（可选）

    Returns:
        报告字典
    """
    report = {
        "metadata": {
            "generated_at": datetime.now().isoformat(),
            "total_questions": len(questions),
            "subset": subset or "all",
            "ragas_version": "0.4.3",
            "model": settings.LLM_MODEL,
            "embed_model": settings.EMBED_MODEL,
        },
        "summary": {
            "metric_means": eval_results["metric_means"],
        },
        "per_question": eval_results["per_question_results"],
    }

    # 确保输出目录存在
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    return report


def compare_reports(report_a_path: str, report_b_path: str) -> None:
    """
    对比两个评估报告，输出各指标的 delta 值（EVAL-003）。

    Args:
        report_a_path: baseline 报告路径
        report_b_path: latest 报告路径
    """
    with open(report_a_path, "r", encoding="utf-8") as f:
        report_a = json.load(f)
    with open(report_b_path, "r", encoding="utf-8") as f:
        report_b = json.load(f)

    means_a = report_a["summary"]["metric_means"]
    means_b = report_b["summary"]["metric_means"]

    print(f"\n{'='*70}")
    print(f"📊 评估报告对比")
    print(f"   Baseline: {report_a_path}")
    print(f"   Latest:   {report_b_path}")
    print(f"{'='*70}")
    print(f"{'指标':<25} {'Baseline':>10} {'Latest':>10} {'Delta':>10} {'状态':>8}")
    print(f"{'-'*70}")

    metric_display_names = {
        "faithfulness": "Faithfulness（忠实度）",
        "answer_relevancy": "Answer Relevancy（答案相关性）",
        "context_precision": "Context Precision（上下文精确度）",
        "context_recall": "Context Recall（上下文召回率）",
    }

    for metric_key, display_name in metric_display_names.items():
        val_a = means_a.get(metric_key)
        val_b = means_b.get(metric_key)

        if val_a is None or val_b is None:
            print(f"{display_name:<25} {'N/A':>10} {'N/A':>10} {'N/A':>10} {'⚠️ 缺失':>8}")
            continue

        delta = val_b - val_a
        if delta > 0.05:
            status = "✅ 改进"
        elif delta < -0.05:
            status = "❌ 退步"
        else:
            status = "⚠️ 持平"

        print(f"{display_name:<25} {val_a:>10.4f} {val_b:>10.4f} {delta:>+10.4f} {status:>8}")

    print(f"{'='*70}")
    print(f"注：delta > 0.05 为显著改进，< -0.05 为退步")


def main():
    parser = argparse.ArgumentParser(description="RAG 系统 RAGAS 评估脚本")
    parser.add_argument(
        "--output",
        default="eval/reports/baseline_report.json",
        help="输出报告路径（默认：eval/reports/baseline_report.json）",
    )
    parser.add_argument(
        "--subset",
        default=None,
        choices=["trend", "career", "methodology", "skills", "interview", "out_of_scope"],
        help="只评估指定 doc_type 的题目",
    )
    parser.add_argument(
        "--compare",
        nargs=2,
        metavar=("BASELINE", "LATEST"),
        help="对比两个报告文件（EVAL-003 模式）",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="只打印题目列表，不实际运行评估",
    )
    parser.add_argument(
        "--dataset",
        default="eval/eval_dataset.json",
        help="评估集路径（默认：eval/eval_dataset.json）",
    )

    args = parser.parse_args()

    # ── 对比模式（EVAL-003）──────────────────────────────────────
    if args.compare:
        compare_reports(args.compare[0], args.compare[1])
        return

    # ── 评估模式（EVAL-002）──────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"🚀 RAG 系统 RAGAS 评估")
    print(f"   数据集：{args.dataset}")
    print(f"   输出：{args.output}")
    if args.subset:
        print(f"   过滤：subset={args.subset}")
    print(f"{'='*60}\n")

    # 加载评估集
    questions = load_eval_dataset(args.dataset, subset=args.subset)

    if args.dry_run:
        print(f"\n📋 Dry-run 模式，共 {len(questions)} 题：")
        for q in questions:
            print(f"   [{q['id']}] [{q['difficulty']}] {q['question'][:60]}...")
        return

    if not questions:
        print("❌ 没有找到符合条件的题目")
        sys.exit(1)

    # 加载 RAG 引擎
    print(f"\n⏳ 加载 RAG 引擎...")
    try:
        query_engine = load_query_engine(use_hyde=False)  # 评估时关闭 HyDE，减少 API 调用
        print(f"✅ RAG 引擎加载完成")
    except Exception as e:
        print(f"❌ RAG 引擎加载失败：{e}")
        sys.exit(1)

    # 运行评估
    eval_results = evaluate_with_ragas(
        questions=questions,
        query_engine=query_engine,
        llm_model=settings.LLM_MODEL,
        api_key=settings.API_KEY,
        api_base=settings.API_BASE_URL,
    )

    # 生成报告
    report = generate_report(
        eval_results=eval_results,
        questions=questions,
        output_path=args.output,
        subset=args.subset,
    )

    # 打印摘要
    print(f"\n{'='*60}")
    print(f"📊 评估结果摘要")
    print(f"{'='*60}")
    for metric, value in report["summary"]["metric_means"].items():
        if value is not None:
            print(f"   {metric:<30}: {value:.4f}")
        else:
            print(f"   {metric:<30}: N/A")
    print(f"\n✅ 报告已保存到：{args.output}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
