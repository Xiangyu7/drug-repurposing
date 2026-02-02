# Step 4 Pipeline (最优/最高效版)

你要的目标：**尽量自动化（AI/RAG预填）+ 最小化人工步骤**，并输出可直接用于 repurposing 的负结果池。

## 推荐运行（最优）
这会自动使用 CT.gov 缓存版本（减少 429 / 更快）：
```bash
python step4_pipeline_best.py --all
```

不跑 PubMed（网络不方便时）：
```bash
python step4_pipeline_best.py --all --no-pubmed
```

跳过已存在输出（断点续跑）：
```bash
python step4_pipeline_best.py --all --skip-existing
```

## 你需要的输入文件（来自 Step1-3）
- manual_review_queue.csv
- poolA_trials.csv
- poolA_drug_level.csv

## 人工干预点（最小化）
你只需要看 **LOW/UNCLEAR/MIXED**：
- manual_review_only_low_route2.xlsx
- step4_manual_review_minimal.csv（final=U）

其余 HIGH/MED 会自动落表。

## 最终关键产出
- poolA_negative_drug_level.csv （真负结果池：默认只收 primary_endpoint_met_final == "N"）
- poolA_drug_level_labeled.csv
- poolA_trials_labeled.csv
- qc_step4_merge_summary.csv
- manual_review_minimal.csv

## 文件整理建议（避免误跑）
保留（主流程）：
- step4_pipeline_best.py
- step4_ai_prefill_ctgov_only_cached.py
- step4_route2_ctgov_structured_cached.py
- step4_route2_pubmed_supplement.py
- step4_final_trial_labels.py
- step4_merge_to_poolA.py

归档（旧的全人工路线）：
- step4_make_review_sheet.py
- step4_merge_labels.py
