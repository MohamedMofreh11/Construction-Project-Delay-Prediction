# ملخص النتائج النهائية — تحليل مخاطر تأخر المشروعات

## نطاق البيانات
- إجمالي المشروعات: **4,000** مشروع.
- عدد العوامل: **50** (23 رقمية و27 تصنيفية).
- المشروعات المتأخرة: **1,600 (40.0%)**.
- المشروعات غير المتأخرة: **2,400 (60.0%)**.
- القيم الناقصة بعد المعالجة: **0**.

## أعلى 10 عوامل حسب قوة الارتباط الإحصائي

| الترتيب | العامل | الطريقة | قوة الارتباط | التفسير |
|---:|---|---|---:|---|
| 1 | Risk_Level | Bias-corrected Cramer's V | 0.2049 | Weak |
| 2 | Complexity_Score | Point-Biserial | 0.1804 | Weak |
| 3 | External_Dependencies_Count | Point-Biserial | 0.1521 | Weak |
| 4 | Estimated_Timeline_Months | Point-Biserial | 0.1313 | Weak |
| 5 | Project_Type | Bias-corrected Cramer's V | 0.1156 | Weak |
| 6 | Industry_Volatility | Bias-corrected Cramer's V | 0.1091 | Weak |
| 7 | Current_Phase_Duration_Months | Point-Biserial | 0.1026 | Weak |
| 8 | Stakeholder_Count | Point-Biserial | 0.1015 | Weak |
| 9 | Project_Budget_USD | Point-Biserial | 0.0944 | Very Weak |
| 10 | Org_Process_Maturity | Bias-corrected Cramer's V | 0.0825 | Very Weak |

## معدل التأخير حسب مستوى المخاطر

| مستوى المخاطر | عدد المشروعات | مشروعات متأخرة | معدل التأخير |
|---|---:|---:|---:|
| Critical | 762 | 429 | 56.3% |
| High | 1,036 | 474 | 45.8% |
| Medium | 1,396 | 474 | 34.0% |
| Low | 806 | 223 | 27.7% |

## طريقة فهم النتائج
- الارتباط يقيس العلاقة الإحصائية ولا يثبت أن العامل يسبب التأخير.
- Point-Biserial مستخدم للعوامل الرقمية، وCramér's V للعوامل التصنيفية.
- تم تصحيح قيم P باستخدام Benjamini-Hochberg FDR عبر 50 عاملًا.
- `Risk_Level` موجود في ملف خصائص المشروع المصدر، ولا ينشئه كود الدمج من `Delayed`؛ لكن معادلة إنشائه في مولّد البيانات غير موثقة بالكامل، ولذلك نفسره بحذر كعامل مرتبط إحصائيًا فقط.
- البيانات محاكاة تعليمية، ونسبة 40% تأخير هي سيناريو معدل وليست نسبة سوقية مثبتة.
- هذه النسخة تحليل إحصائي فقط: لا تتضمن تدريب موديل أو اختبارات أداء أو توقعات مشروعات.

## ملفات النتائج
الملف الموحد للجداول هو `data/processed/FINAL_PROJECT_RESULTS.xlsx`، والرسوم داخل `reports/charts/`.