# 01 - المشكل والـ Scope

## المشكل
شي واحد كيبني RAG (chatbot كيجاوب من documents ديالو) وكيبدل فيه: chunk size، embedding model،
retrieval strategy، LLM... وما عندوش طريقة يعرف واش التغيير حسّن ولا خسّر الجودة.
كيبقى كيجرب بالعين: "كيبان لي مزيان".

## الهدف
أداة كتقيس جودة RAG بأرقام قابلة للمقارنة، باش نقدرو نقارنو strategy ب strategy
ونعرفو بالضبط فين المشكل: retrieval ولا generation.

## شنو كنقيسو (metrics)
| Metric | السؤال |
|---|---|
| faithfulness | واش الجواب مبني على الـ context (بلا hallucination)؟ |
| answer relevancy | واش الجواب كيجاوب على السؤال؟ |
| context precision | واش الـ chunks المهمة جاو الأولين؟ |
| context recall | واش لقينا الـ chunks لي فيها الجواب؟ |
| correctness | واش الجواب مطابق للجواب المتوقع؟ |

## In scope (v1)
- Projects: كل project عندو documents وtest sets.
- رفع documents وبناء index لكل strategy.
- Test set: أسئلة + أجوبة متوقعة (يدوي أو import JSON).
- تشغيل evaluation وحفظ النتائج (scores, latency, cost, retrieval trace).
- مقارنة بين runs.
- CLI + Web UI فوق نفس الـ engine.

## Out of scope (دابا)
- Authentication / multi-user.
- Strategies معقدة (graph, agentic) - من بعد الـ baseline.
- Managed cloud search.

## Non-goals
ماشي أداة كتبني RAG للإنتاج؛ هي كتقيّم RAGs.

## معايير النجاح (v1)
1. نشغل evaluation على test set ديال 10+ أسئلة بأمر واحد.
2. نقارن strategy بسيطة ب strategy أخرى بأرقام.
3. النتائج reproducible (config + versions محفوظين مع الـ run).

## أسئلة مفتوحة
- شنو الـ domain ديال الـ documents؟
- أي LLM provider (OpenAI / Ollama / ...)؟
