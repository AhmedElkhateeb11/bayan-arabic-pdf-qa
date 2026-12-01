# Bayan corpus v1 — evaluation generation report

Date: 2026-11-05 (Africa/Cairo). Model: GPT-6 (Codex; exact deployment version not exposed). Seed: `2026`.

## Deliverables and status

300 Arabic questions: 230 answerable and 70 unanswerable. No train/dev/test split was made. Every row is marked `unverified`; automated consistency checks and a model review do not constitute independent human verification. The exact serving model build is unavailable, so no build number has been invented.

## Sampling and drafting

The input contains 6,729 passages in 24 documents. Python `random.seed(2026)` was applied once, then each document’s complete passage list was uniformly randomly permuted in quota.csv order with `random.sample(pool, len(pool))`. Short passages and exact duplicates were filtered, and candidates were read in this seeded order with further inspection as needed. Questions were drafted by the model from readable candidates; deterministic word-order artifacts or isolated errors outside a usable answer fragment were inspected, and unsafe items were replaced. No OCR, web search, outside answer source, or information about the target QA system was used.

Progress checkpoints were saved after approximately 20–27 drafted items (with smaller initial checkpoints), followed by unanswerable checkpoints at 25, 50 and 70. The final dataset is not shuffled; its order does not represent a split. Document IDs are parsed at the final `_p` page suffix so that `_pub` within WIPO IDs is preserved.

## Type counts

| Type | Target | Produced |
|---|---:|---:|
| factoid | 90 | 90 |
| explanation | 55 | 55 |
| numeric | 30 | 30 |
| list | 25 | 25 |
| multi_passage | 30 | 30 |
| unanswerable | 70 | 70 |

Unanswerable balance: 35 near_miss and 35 out_of_corpus.

## Document quotas

A question is charged only to its first supporting passage’s document. Additional evidence in another document does not change the allocation.

| Document | Quota | Produced | Shortfall |
|---|---:|---:|---:|
| itu_ageing_AR | 8 | 8 | 0 |
| unesco_mapping_report_AR | 9 | 9 | 0 |
| unesco_osce_guide_AR | 9 | 9 | 0 |
| unesdoc_ai_ethics_rec_AR | 8 | 8 | 0 |
| unesdoc_gem2017_summary_AR | 9 | 9 | 0 |
| who_10665_374907 | 10 | 10 | 0 |
| who_10665_375305 | 9 | 9 | 0 |
| who_10665_375726 | 10 | 10 | 0 |
| who_10665_375765 | 9 | 9 | 0 |
| who_10665_376613 | 11 | 11 | 0 |
| who_10665_376816 | 10 | 10 | 0 |
| who_10665_379518 | 11 | 11 | 0 |
| who_10665_381125 | 10 | 10 | 0 |
| who_10665_383109 | 12 | 12 | 0 |
| who_10665_384647 | 10 | 10 | 0 |
| who_10665_385155 | 12 | 12 | 0 |
| who_10665_386807 | 10 | 10 | 0 |
| who_10665_387396 | 11 | 11 | 0 |
| who_emro_9789292740542_AR | 11 | 11 | 0 |
| wipo_pub_450_2020_AR | 7 | 7 | 0 |
| wipo_pub_498_1_AR | 7 | 7 | 0 |
| wipo_pub_900_1_AR | 9 | 9 | 0 |
| wipo_pub_917_1_AR | 9 | 9 | 0 |
| wipo_pub_961_AR | 9 | 9 | 0 |

Total quota shortfall: **0**.

## Automated self-check results

- Exact substring spans: **PASS**, 268 of 268. Source strings were preserved character for character; no spelling was repaired in evidence.
- Passage/document/page integrity: **PASS**. All IDs exist; all supporting pages are reconstructed from source metadata.
- Counts and per-document quotas: **PASS**, including all six type counts and the 35/35 unanswerable balance.
- Answer length: **PASS**, all reference answers are at most 40 whitespace-delimited words.
- Multi-passage evidence: **PASS**, all 30 multi-passage questions contain exact evidence from at least two distinct primary passages. Alternatives can corroborate parts of the evidence.
- Normalized exact/near-duplicate screen: **PASS**, 0 pairs with character SequenceMatcher ratio ≥0.84 or token-set Jaccard ≥0.65; all 44,850 question pairs compared. A model also replaced an overlapping count/list pair.
- Consecutive copying: **PASS**, no question has a run longer than four normalized word tokens from any cited supporting passage. No named-entity exemption was needed. All violations: none.
- Key-term paraphrase: **PASS**, 90/300 (30.0%) questions have an explicitly logged source-term → synonym/related-phrase pair in notes. This is a model-judged semantic annotation with a code check that both phrases occur in the stated locations.
- Unanswerable logs: **PASS**, at least three actual normalized searches per item, 210 queries in total; all 35 near-miss notes name a valid closest passage.
- Schema, IDs Q0001–Q0300, Arabic abstention wording, empty unanswerable evidence, and unverified status: **PASS**.
- CSV: **PASS**, UTF-8 BOM present, 300 records read back, question/answer fields match JSONL, all five reviewer fields empty.

## Search and alternative evidence audit

Normalization removes Arabic diacritics and tatweel and maps أ/إ/آ→ا, ى→ي, ة→ه. In query logs, `&` means all listed normalized substrings must occur in the same passage. Every query scans all 6,729 passage texts. Related terms and Latin names were used where relevant.

Answerable searches executed: 460. Additional equivalent or partial supporting passages were explicitly added to 39 questions after inspection. Generic matches such as CLICK inside MIL CLICKS, a year alone, or PubMed in an unrelated review were excluded. No contradiction was identified among the inspected relevant search results; no claim of exhaustive semantic contradiction detection is made.

Keyword searches support the absence judgments but cannot mathematically prove that no paraphrase or damaged spelling elsewhere could answer a question. These labels require human review, which is why every row remains unverified. Historical figures and policy descriptions are evaluated against this fixed corpus, not current real-world rules. Direct counts from explicit enumerations are identified in notes.

### Answerable search log

- **Q0001**: `التنقل & المسنين` (7 hits); `النقل & الحكومات` (0 hits).
- **Q0002**: `نقاط القوة & الحواجز` (2 hits); `المسنين & التصور` (4 hits).
- **Q0003**: `SilverEco` (1 hits); `البوابة & الفضي` (1 hits).
- **Q0004**: `SilverEco` (1 hits); `الفضي & مستقلين` (1 hits).
- **Q0005**: `المستعملين النهائيين & شموليتها` (1 hits); `الأكاديمية & جودة` (5 hits).
- **Q0006**: `بصفة دورية & النفاذ` (1 hits); `الاتجاهات التكنولوجية & مراجعة` (1 hits).
- **Q0007**: `إنتاجية & المسنين` (3 hits); `تكامل الأعمار` (1 hits).
- **Q0008**: `التنقل & المسنين` (7 hits); `ظروف عمل مرنة` (1 hits).
- **Q0009**: `الأمية & تونس & الجزائر` (2 hits); `مكافحة الأمية & المدخلات` (2 hits).
- **Q0010**: `أي دولة عربية & الكفاءة` (1 hits); `المشاركة & الملموسة` (1 hits).
- **Q0011**: `كالجزائر & كلبنان` (1 hits); `التعليم & إعلان نوايا` (2 hits).
- **Q0012**: `أغفلت & وزارات` (1 hits); `بعد المدرسي & الفصل` (1 hits).
- **Q0013**: `الإقليمي & أولوياتها & اليونسكو` (1 hits); `الطوعية & مواءمتها` (3 hits).
- **Q0014**: `الغايات & مواءمتها` (3 hits); `أولوياتها & التقارير` (3 hits).
- **Q0015**: `منتدى & وزارات التعليم` (3 hits); `مستويات واقعية & الطموح` (3 hits).
- **Q0016**: `منتدى دوري` (3 hits); `وزارات التعليم & خطط` (4 hits).
- **Q0017**: `أي دولة عربية & الكفاءة` (1 hits); `أغفلت & وزارات` (1 hits).
- **Q0018**: `2004 & التحالف` (1 hits); `المدن & العنصرية` (1 hits).
- **Q0019**: `المؤسسات الوطنية & الشكاوى` (3 hits); `مراجعة القوانين & الحماية` (1 hits).
- **Q0020**: `مستقلة & مموَّلة` (1 hits); `الوطنية & منظمة جيداً` (1 hits).
- **Q0021**: `الروايات الشخصية & التنوع` (1 hits); `المعتقدات & الممارسات & اليهود` (1 hits).
- **Q0022**: `الهولوكوست & اللامبالاة` (1 hits); `الجهر بآرائهم & التمييز` (1 hits).
- **Q0023**: `الدعاية & بحوث` (1 hits); `الفجوة & الماضي & الحاضر` (1 hits).
- **Q0024**: `تمحيص المعلومات & الحالات` (1 hits); `التفكير & فرادى` (1 hits).
- **Q0025**: `هيمنة & الأقران` (1 hits); `القيادة & مجموعات` (5 hits).
- **Q0026**: `الدعاية & بحوث` (1 hits); `هيمنة & الأقران` (1 hits).
- **Q0027**: `اختبار الدخان & الهواء` (1 hits); `الطرد المركزي & توقف` (1 hits).
- **Q0028**: `الطرد المركزي & خارج & خزانة` (3 hits); `الرذاذ & تدفق الهواء` (1 hits).
- **Q0029**: `القسم الرابع & ثلاثة مواقف` (1 hits); `تقدير المخاطر & دروس` (9 hits).
- **Q0030**: `وجهات النظر & الموظفين` (2 hits); `الأدوار والواجبات & المخاطر` (1 hits).
- **Q0031**: `جان & التسلسل` (5 hits); `عزلة مزرعة البراز` (1 hits).
- **Q0032**: `جان & مزرعة براز` (1 hits); `الصحة العامة & البراز` (1 hits).
- **Q0033**: `المخاطر المتبقية` (29 hits); `تبقى & تدابير ضبط` (27 hits).
- **Q0034**: `المتبقية & وقف النشاط` (1 hits); `إضافية & غير مقبولة` (6 hits).
- **Q0035**: `التغيرات & حالتهم الصحية` (2 hits); `إعادة التقدير & المعدات` (1 hits).
- **Q0036**: `الطرد المركزي & خارج & خزانة` (3 hits); `إعادة التقدير & المعدات` (1 hits).
- **Q0037**: `تنتهي صلاحيته & أولاً` (20 hits); `فاقد الأدوية & أولوية` (1 hits).
- **Q0038**: `بأرقام كبيرة & الصلاحية` (3 hits); `الصناديق & الأوجه` (3 hits).
- **Q0039**: `باردة وجافة & الأدوية` (2 hits); `ارتفاع مناسب & التلف` (3 hits).
- **Q0040**: `برازيكوانتيل & البلهارسيات` (3 hits); `praziquantel` (0 hits).
- **Q0041**: `أزيثروميسين & العليقي` (2 hits); `التراخوما & الأدوية` (12 hits).
- **Q0042**: `المذكرة & ثلاثة عناصر` (1 hits); `أزيثروميسين & مذكرة تفاهم` (2 hits).
- **Q0043**: `فايزر & الشواغل` (1 hits); `أزيثروميسين & الأحداث السلبية` (1 hits).
- **Q0044**: `الوثائق & مفقودة` (5 hits); `الإقليمي & قبول الشحنة` (3 hits).
- **Q0045**: `الكمية الزائدة & فاتورة جديدة` (3 hits); `السائق & المقبولة` (6 hits).
- **Q0046**: `بأرقام كبيرة & الصلاحية` (3 hits); `الوثائق & مفقودة` (5 hits).
- **Q0047**: `تحسين صحة الإنسان & تفشي` (1 hits); `الذكاء & التضامن & الصحية` (1 hits).
- **Q0048**: `الصحية العالمية & اليقين` (1 hits); `التضامن الدولي & المخاطر` (1 hits).
- **Q0049**: `الطعن & جبر الضرر` (1 hits); `المحتويات & إشعارات` (1 hits).
- **Q0050**: `المغالطة الإعلامية & المهارات` (1 hits); `التضليل & التفكير النقدي` (1 hits).
- **Q0051**: `ملائمة للظروف المحلية` (1 hits); `التعددية اللغوية & الثقافي` (1 hits).
- **Q0052**: `تمثيل سكانها & البيانات` (1 hits); `التنوع والشمول & الأفرقة` (1 hits).
- **Q0053**: `عزو المسؤولية` (3 hits); `جهة محددة & مساءلتها` (1 hits).
- **Q0054**: `الطعن & جبر الضرر` (1 hits); `عزو المسؤولية` (3 hits).
- **Q0055**: `المعايير & الإنصاف & الرصد` (1 hits); `الأدوات & تعبئة` (7 hits).
- **Q0056**: `تعبئة كبيرة & المعايير` (1 hits); `الرصد & الأدوات اللازمة` (1 hits).
- **Q0057**: `الانتظار & اليونيسيف` (1 hits); `صندوق & الطوارئ` (3 hits).
- **Q0058**: `تجسير الفجوة & المساعدة` (1 hits); `الانتظار & الإنمائية` (1 hits).
- **Q0059**: `نتائج الاختبارات & الوالدين` (1 hits); `المنهاج الدراسي المغطى` (1 hits).
- **Q0060**: `التقييمات الأكثر دقة` (1 hits); `مصادر متعددة & الموارد` (1 hits).
- **Q0061**: `الأردن & ثلاث سنوات` (2 hits); `الامتحان الوطني & صف` (1 hits).
- **Q0062**: `الأردن & مواد الامتحان` (1 hits); `مقارنتها & تتغير` (1 hits).
- **Q0063**: `تعبئة كبيرة & المعايير` (1 hits); `مصادر متعددة & الموارد` (1 hits).
- **Q0064**: `لائحة وطنية & نقاط اتصال` (1 hits); `لجان & الممارسين` (1 hits).
- **Q0065**: `صغار أصحاب العمل & اللوائح` (1 hits); `فرادى الممارسين` (1 hits).
- **Q0066**: `باراغواي & 2019` (2 hits); `أمراً تنفيذياً & المهنية` (1 hits).
- **Q0067**: `باراغواي & علم النفس` (1 hits); `الطب المهني & دراسة بيئة العمل` (2 hits).
- **Q0068**: `البرتغال & للأسماء` (1 hits); `نظام الإخطار & دون أي ذكر` (1 hits).
- **Q0069**: `البرتغال & المديرية العامة` (0 hits); `نظام الإخطار & الموقع الشبكي` (1 hits).
- **Q0070**: `الرصد النشط & المهنية` (1 hits); `استباقي & الامتثال` (1 hits).
- **Q0071**: `الرصد التفاعلي` (1 hits); `الإبلاغ & الغياب & المهنية` (1 hits).
- **Q0072**: `صغار أصحاب العمل & التأمين` (1 hits); `الرصد النشط & المهنية` (1 hits).
- **Q0073**: `الموارد البشرية & الكشف` (1 hits); `الأزمة & جمع البيانات` (1 hits).
- **Q0074**: `التأهب & السياق المحلي` (3 hits); `نظم الترصُّد & شكل` (14 hits).
- **Q0075**: `تتعطل & الترصُّد` (3 hits); `النزاعات & استجابة جديدة` (1 hits).
- **Q0076**: `تكييف تعاريف الأحداث` (2 hits); `خبرة مواقع الإبلاغ` (1 hits).
- **Q0077**: `الاستراتيجية الأنسب & الموارد` (1 hits); `الأحداث & الاحتياجات` (17 hits).
- **Q0078**: `دون اتصال بالإنترنت & الترصُّد` (1 hits); `مرونة النظام & البيانات` (1 hits).
- **Q0079**: `الحواسيب المتوافرة` (1 hits); `معايير نظام التشغيل & الترصُّد` (1 hits).
- **Q0080**: `عزل الحالات & النزفية` (1 hits); `الوقاية من التعرض & الحمى` (1 hits).
- **Q0081**: `الحجم الحقيقي & الفاشية` (1 hits); `نسبة صغيرة & الحالات` (1 hits).
- **Q0082**: `تتعطل & الترصُّد` (3 hits); `الاستراتيجية الأنسب & الموارد` (1 hits).
- **Q0083**: `دون اتصال بالإنترنت & الترصُّد` (1 hits); `الحجم الحقيقي & الفاشية` (1 hits).
- **Q0084**: `آليات الإنفاذ & المنصات` (1 hits); `سلاسل توريد & واجبات` (1 hits).
- **Q0085**: `واجبات قانونية & الطفل` (1 hits); `قوية ومتناسبة` (1 hits).
- **Q0086**: `التسويق & الخصوصية & التعبير` (1 hits); `الحكومات & الحقوق الأخرى` (1 hits).
- **Q0087**: `المقابلات شبه المنظمة & القانونية` (1 hits); `البحث المكتبي & التسويق` (1 hits).
- **Q0088**: `التزامات الإفصاح & التسويق` (14 hits); `تقييم البيئة القانونية` (5 hits).
- **Q0089**: `سحب الإعلان & المضيف` (1 hits); `إزالة الإعلان & الممتثل` (1 hits).
- **Q0090**: `نانتير & Vype` (1 hits); `نانتير & الترويج` (1 hits).
- **Q0091**: `CLICK` (2 hits); `إطار الرصد & الأطفال` (1 hits).
- **Q0092**: `CLICK` (2 hits); `يرسم خرائط & الشاشة` (1 hits).
- **Q0093**: `CLICK` (2 hits); `التسويق & الخصوصية & التعبير` (1 hits).
- **Q0094**: `العنوان والملخص & أكياس` (1 hits); `PubMed & فحصها` (1 hits).
- **Q0095**: `PubMed & أكياس` (2 hits); `PubMed & تنظيم` (4 hits).
- **Q0096**: `الحصائل أسوأ & أقلعوا` (1 hits); `التبغ المُسخّن & إيجابي` (3 hits).
- **Q0097**: `طريقة قياسية & النيكوتين` (1 hits); `الأدوات والمهارات & مكلّفة` (1 hits).
- **Q0098**: `خصائص تصميم & جاذبية` (1 hits); `العوامل المنكّهة & مبرر` (1 hits).
- **Q0099**: `المستقلب الرئيسي & الكوتينين` (1 hits); `امتصاص النيكوتين` (8 hits).
- **Q0100**: `الكوتينين & البلازما` (1 hits); `الكوتينين & اللعاب` (1 hits).
- **Q0101**: `تأثير أقل & الاستنشاق` (1 hits); `المدخنين المعتادين & المر` (1 hits).
- **Q0102**: `يرتدع الشباب` (1 hits); `غير المدخنين & الحاد والمر` (1 hits).
- **Q0103**: `يرتدع الشباب` (1 hits); `الحصائل أسوأ & أقلعوا` (1 hits).
- **Q0104**: `المستقلب الرئيسي & الكوتينين` (1 hits); `الحصائل أسوأ & أقلعوا` (1 hits).
- **Q0105**: `تعاريف موحدة & متسقة` (1 hits); `ترصُّد السل & قابلة للمقارنة` (3 hits).
- **Q0106**: `الوزن & الأحداث الضائرة & السل` (1 hits); `الالتزام بالعلاج & كل زيارة` (1 hits).
- **Q0107**: `الأنظمة الورقية & مرهق` (1 hits); `تستغرق وقتاً & السل` (0 hits).
- **Q0108**: `إدخال البيانات & اليومية` (1 hits); `تفاعلي & المستخدمين` (3 hits).
- **Q0109**: `البيانات الناقصة & العيادات` (1 hits); `التغذية المرتدة & الاتصال` (1 hits).
- **Q0110**: `لوحات معلومات & السل` (3 hits); `جداول وخرائط & الترصُّد` (1 hits).
- **Q0111**: `الاكتمال & الاتساق الداخلي` (3 hits); `لوحات & جودة البيانات` (4 hits).
- **Q0112**: `الربط الصحيح & المختبرات` (1 hits); `تدقيق منتظمة & الجرثومية` (1 hits).
- **Q0113**: `إندونيسيا & سنوي` (5 hits); `تقرير وطني & الترصّد` (1 hits).
- **Q0114**: `البيانات الناقصة & العيادات` (1 hits); `تنبيهات & المتلقّي` (2 hits).
- **Q0115**: `نظام الرعاية الصحية & شركائه` (1 hits); `المتطوعين & دعمهم` (1 hits).
- **Q0116**: `مباشرةً للمسنين & التدريب` (1 hits); `أصحاب المصلحة & الإشراف` (13 hits).
- **Q0117**: `قصور الغدة الدرقية & تحليل دم` (1 hits); `الدرقية & المسنين` (1 hits).
- **Q0118**: `يُفاقم الألم & الاكتئاب` (1 hits); `دائرة مفرغة & الألم` (1 hits).
- **Q0119**: `دعم الذاكرة & الأدوية` (1 hits); `تحفيز الذاكرة & المنتجات` (1 hits).
- **Q0120**: `تمكين الشخص & التأهيل` (1 hits); `التثقيف والإرشاد & التحفيز` (1 hits).
- **Q0121**: `عسر البلع & تمارين` (2 hits); `قوام الطعام & البلع` (2 hits).
- **Q0122**: `قوام الطعام & البلع` (2 hits); `عسر البلع & التأهيل` (1 hits).
- **Q0123**: `السَلَس & الوصمة` (3 hits); `عدم الإبلاغ & البولي` (1 hits).
- **Q0124**: `السَلَس & التقييم الأساسي` (7 hits); `البولي & المجتمع` (21 hits).
- **Q0125**: `مباشرةً للمسنين & التدريب` (1 hits); `تمكين الشخص & التأهيل` (1 hits).
- **Q0126**: `يُفاقم الألم & الاكتئاب` (1 hits); `السَلَس & الوصمة` (3 hits).
- **Q0127**: `اتفاقات ثنائية & متبادلة` (1 hits); `المصدِّرة & متناسبة` (3 hits).
- **Q0128**: `المعروض المحلي & الاحتفاظ` (1 hits); `سوق العمل الصحي & الضمانات` (0 hits).
- **Q0129**: `2023 & إعلان & الشاملة` (2 hits); `برنامج العمل العام الرابع عشر` (2 hits).
- **Q0130**: `استثمارات كبيرة & الذكاء` (2 hits); `الإنصاف والشمول & التمريض` (4 hits).
- **Q0131**: `تعادل القوة الشرائية & المرتبات` (2 hits); `المقارنة بين الأقاليم & السلع` (1 hits).
- **Q0132**: `المرتبات & المساهمات الاجتماعية` (1 hits); `دخول سوق العمل & الأجر` (1 hits).
- **Q0133**: `مسؤول التنسيق & التخطيط` (1 hits); `كبير مسؤولي التمريض & غير مسؤول` (1 hits).
- **Q0134**: `بعد الجائحة & مختلطة` (1 hits); `تعليم التمريض & تفضيلات` (1 hits).
- **Q0135**: `تعليم التمريض & الحوسبة` (1 hits); `غياب المناهج الدراسية الرقمية` (1 hits).
- **Q0136**: `استثمارات كبيرة & الذكاء` (2 hits); `غياب المناهج الدراسية الرقمية` (1 hits).
- **Q0137**: `الإفراط & لف المولود` (1 hits); `تقوية العضلات & حركات` (1 hits).
- **Q0138**: `الحركات غير مقصودة` (1 hits); `المولود & متشنجة` (1 hits).
- **Q0139**: `الصيف & النونية` (1 hits); `لقلة الملابس & المرحاض` (1 hits).
- **Q0140**: `15 & النونية` (1 hits); `ثلاثة أيام & القصرية` (1 hits).
- **Q0141**: `تحميم طفلها & مقدمًا` (1 hits); `الغرق & الاستحمام` (3 hits).
- **Q0142**: `عضلات العنق & ضعيفة` (1 hits); `تسند رأس طفلها` (1 hits).
- **Q0143**: `البكاء & الضوضاء` (1 hits); `الحفَاض المبتل & الخوف` (0 hits).
- **Q0144**: `يختارهم المجتمع` (1 hits); `مستجيبين له & العاملين` (1 hits).
- **Q0145**: `الاكتفاء بالرضاعة` (1 hits); `تقل أعمارهم عن ستة أشهر & الأطعمة` (1 hits).
- **Q0146**: `علامة خطورة & إحالة عاجلة` (3 hits); `مرفق صحي & حالة خطيرة` (1 hits).
- **Q0147**: `الإفراط & لف المولود` (1 hits); `عضلات العنق & ضعيفة` (1 hits).
- **Q0148**: `الغرق & الاستحمام` (3 hits); `دون رقابة & مرتفع` (2 hits).
- **Q0149**: `الدعم غير الطبي` (1 hits); `المستشفيات & بنك الدم & الصيانة` (1 hits).
- **Q0150**: `علامات الفرز & المعدات` (1 hits); `الطلب المتزايد & المستشفيات` (4 hits).
- **Q0151**: `تلبية الاحتياجات الفورية & الأضرار` (1 hits); `السلامة الهيكلية & تقييم` (2 hits).
- **Q0152**: `الإصلاح والاستبدال & المستشفى` (1 hits); `الأضرار المادية & المعدات` (0 hits).
- **Q0153**: `معدل استهلاك & مراكز` (1 hits); `الإمداد المتبقي & معدات` (1 hits).
- **Q0154**: `متوسط معدل الاستهلاك` (1 hits); `المدة & الحماية الشخصية` (1 hits).
- **Q0155**: `رئيس قسم العمليات & التكتيكية` (2 hits); `اجتماع & اللوجستيات & السلامة` (1 hits).
- **Q0156**: `التكتيكية & ممثل التخطيط` (1 hits); `اللوجستيات & مسؤول السلامة` (1 hits).
- **Q0157**: `الاستجابة للكوارث & إنقاذ` (1 hits); `الاحتياجات الأساسية & مباشرةً` (1 hits).
- **Q0158**: `علامات الفرز & المعدات` (1 hits); `متوسط معدل الاستهلاك` (1 hits).
- **Q0159**: `نطاق ممارسة & حزمة الحد الأدنى` (1 hits); `السياسات الوطنية & مسارات الإحالة` (1 hits).
- **Q0160**: `العناصر الغذائية الأساسية & الماء` (1 hits); `الكربوهيدرات & الرفاه` (1 hits).
- **Q0161**: `أستانا & 2018` (5 hits); `الأداء الأمثل & المبادئ` (2 hits).
- **Q0162**: `الثانية والسبعين & 2019` (1 hits); `العاملون الصحيون المجتمعيون & القرار` (5 hits).
- **Q0163**: `التداخلية` (1 hits); `التمييز والحرمان & الفوارق` (1 hits).
- **Q0164**: `التاريخية والهيكلية` (1 hits); `العنصرية & فرص العمل` (1 hits).
- **Q0165**: `التعليم القائم على الكفاءة` (8 hits); `التدريب القائم على الوقت` (2 hits).
- **Q0166**: `دليل المناهج & التكيّف المحلي` (0 hits); `مورد تعليمي أساسي` (1 hits).
- **Q0167**: `تقييم ختامي & ساعتين` (1 hits); `أنظمة الجسم & التخصيص الزمني` (1 hits).
- **Q0168**: `نطاق ممارسة & حزمة الحد الأدنى` (1 hits); `التدريب القائم على الوقت` (2 hits).
- **Q0169**: `العناصر الغذائية الأساسية & الماء` (1 hits); `التداخلية` (1 hits).
- **Q0170**: `معهد أونيل` (1 hits); `جورج تاون & الأمراض غير السارية` (1 hits).
- **Q0171**: `ثلاثة مجالات & أونيل` (1 hits); `الحزمة الشاملة & قانونية` (1 hits).
- **Q0172**: `الإيرانية & الشؤون الاجتماعية` (1 hits); `أمانة المحددات` (1 hits).
- **Q0173**: `تقييمات متعمقة & عُمان` (1 hits); `المحددات الاجتماعية & الإمارات` (3 hits).
- **Q0174**: `خمسة عشر & مقاومة` (2 hits); `2019 & البيانات & الميكروبات` (3 hits).
- **Q0175**: `معاودة ظهور & النزاعات` (1 hits); `الأوبئة المدمرة & المناخ` (1 hits).
- **Q0176**: `الرعاية الصحية الأولية & السارية` (8 hits); `تعزيز النظم الصحية & الترصد` (1 hits).
- **Q0177**: `ثمانية عشر & مقاومة` (2 hits); `نظام الترصد العالمي & الإقليم` (3 hits).
- **Q0178**: `بيانات المرضى & مقاومة` (1 hits); `تصور & الميكروبات & السكان` (1 hits).
- **Q0179**: `معهد أونيل` (1 hits); `الرعاية الصحية الأولية & السارية` (8 hits).
- **Q0180**: `الإيرانية & الشؤون الاجتماعية` (1 hits); `التآزر & وزارات الصحة` (1 hits).
- **Q0181**: `البنية التحتية & رسوم الاستخدام` (1 hits); `الاكتشاف بمساعدة الحاسوب & الكهرباء` (1 hits).
- **Q0182**: `تكلفة ترخيص & الحاسوب` (1 hits); `رسوم الاستخدام & السل` (0 hits).
- **Q0183**: `توافُر القُراء & رواتبهم` (1 hits); `الفعالية لقاء التكاليف & السياق` (1 hits).
- **Q0184**: `الحمض النووي المستمر` (1 hits); `السنوات الخمس السابقة & السل` (3 hits).
- **Q0185**: `الحمض النووي المستمر` (1 hits); `الإصابة السابقة بالسل` (1 hits).
- **Q0186**: `عبء منخفض للغاية & العُصيات` (1 hits); `إنتاج البلغم & خارج الرئة` (1 hits).
- **Q0187**: `تحديد الأولويات & الجهة` (2 hits); `وزارة العدل & هيئة الهجرة` (1 hits).
- **Q0188**: `تقديرات للحصيلة المحتملة` (1 hits); `الأولويات & الكاذبة & تكلفة` (2 hits).
- **Q0189**: `البنية التحتية & رسوم الاستخدام` (1 hits); `الحمض النووي المستمر` (1 hits).
- **Q0190**: `اتفاقية باريس & 1883` (3 hits); `باريس & الملكية الصناعية` (3 hits).
- **Q0191**: `برن & 1886` (1 hits); `برن & المصنفات الأدبية` (2 hits).
- **Q0192**: `الحقوق المجاورة & 50` (1 hits); `الأداء أو التسجيل أو البث` (1 hits).
- **Q0193**: `بسمعة المؤلف` (1 hits); `الحقوق المعنوية & تغييره` (1 hits).
- **Q0194**: `الاقتصادية والمعنوية` (1 hits); `حق المؤلف & الحقوق` (28 hits).
- **Q0195**: `المنفعة والجدة & كافية` (1 hits); `خطوة إبداعية & متوسطة` (1 hits).
- **Q0196**: `خطوة إبداعية & متوسطة` (1 hits); `نسخ مصنف & إذن` (1 hits).
- **Q0197**: `ستة أشهر & تصميم` (4 hits); `الحق في الأولوية & للمرة الأولى` (1 hits).
- **Q0198**: `التصاميم غير المسجلة & ثلاث` (1 hits); `الاتحاد الأوروبي & للجمهور` (3 hits).
- **Q0199**: `حقه السابق & باطلاً` (1 hits); `معارضة & التصميم اللاحق` (1 hits).
- **Q0200**: `حماية التصاميم & بالطابع الإقليمي` (1 hits); `البلد أو الإقليم & مسجلاً` (1 hits).
- **Q0201**: `رصد تسجيل & المحامون` (1 hits); `التصاميم & مقدمي الخدمات` (1 hits).
- **Q0202**: `التفتيش والحجز & التصميم` (0 hits); `السلطات الجمركية & المخالفة` (1 hits).
- **Q0203**: `حماية التصاميم & تصدير` (1 hits); `حقه السابق & باطلاً` (1 hits).
- **Q0204**: `لاتفاقات الترخيص أنواع ثلاثة` (1 hits); `الحصري & انفرادي & غير حصري` (1 hits).
- **Q0205**: `ترخيص انفرادي & واحد` (1 hits); `المرخص & الوحيد & العلامة` (1 hits).
- **Q0206**: `35 & 10 & اسم الحقل` (1 hits); `رسم التسجيل & دقائق` (1 hits).
- **Q0207**: `كرسي & الحماية` (3 hits); `أسمائها & المنافسين` (1 hits).
- **Q0208**: `العلامة الجماعية & التصديق` (2 hits); `أعضاء جمعية & المعايير` (0 hits).
- **Q0209**: `إحصائيات المبيعات & الشهيرة` (1 hits); `أدلة & الحملات الدعائية & سمعتها` (1 hits).
- **Q0210**: `فردا أو كيانا قانونيا` (1 hits); `يعتزم استخدام & تسجيلها` (1 hits).
- **Q0211**: `اسم الحقل & مميزا` (1 hits); `ليس عاما & لتسويق` (1 hits).
- **Q0212**: `كرسي & الحماية` (3 hits); `العلامة الجماعية & التصديق` (2 hits).
- **Q0213**: `وظائف متعددة & طلب البراءة` (1 hits); `تحديد المجال القانوني & التعليمات` (1 hits).
- **Q0214**: `مهلة & 12 & 6` (5 hits); `كشف المخترع & إيداع الطلب` (1 hits).
- **Q0215**: `المخترع & مودع الطلب` (2 hits); `الشركة أو مؤسسة البحث & توظف` (1 hits).
- **Q0216**: `شخص من أهل المهنة & افتراضي` (1 hits); `دون أن يكون عبقريا` (1 hits).
- **Q0217**: `السرّ التجاري & مفعول مباشر` (1 hits); `لا تتطلب تكاليف تسجيل` (1 hits).
- **Q0218**: `كشف مستقل & التجاري` (1 hits); `اكتساب السر & مشروع` (1 hits).
- **Q0219**: `المعارف التقنية الوجيهة` (1 hits); `حالة التقنية الصناعية السابقة & العموم` (3 hits).
- **Q0220**: `العريضة & تاريخ الأولوية` (1 hits); `البيانات المرجعية & المخترع` (1 hits).
- **Q0221**: `السرّ التجاري & التسجيل` (1 hits); `المعارف التقنية الوجيهة` (1 hits).
- **Q0222**: `ثلاث استراتيجيات & التصميم` (2 hits); `الطريق الوطني & الطريق الإقليمي & لاهاي` (1 hits).
- **Q0223**: `حقوق سلبية & الشركة الناشئة` (1 hits); `إلى حقوق الملكية الفكرية الأخرى` (1 hits).
- **Q0224**: `المساحات البيضاء` (2 hits); `المحيط الأزرق & المنافسة` (1 hits).
- **Q0225**: `نظام لاهاي` (12 hits); `الطريق الدولي & تصميم` (1 hits).
- **Q0226**: `كطلبات مشتركة` (1 hits); `تحليل بيانات البراءات & التعاون` (1 hits).
- **Q0227**: `مكتب مساعدة & الوطنية` (1 hits); `حماية الملكية الفكرية & السبل` (1 hits).
- **Q0228**: `المؤسسات الدولية & الاحتضان` (1 hits); `المنظمات الدولية & الخبراء` (1 hits).
- **Q0229**: `رأس مال صغيراً` (1 hits); `الحكومات & منحاً & البراءات` (1 hits).
- **Q0230**: `إلى حقوق الملكية الفكرية الأخرى` (1 hits); `صمام بديل & ترخيص` (1 hits).

### Unanswerable absence-search log

All nonzero matches below were checked for the requested detail or identified as incidental/topic-only matches. For Q0255, wholesale price per litre and relative cost claims do not supply direct manufacturing cost per kilogram.

#### Q0231 (near_miss)

ما رسم الاشتراك الشهري باليورو في بوابة SilverEco.org؟

Closest related passage: itu_ageing_AR_p0029_3. The requested specific fact is not supplied.

- `SilverEco & اشتراك` — 0 hits.
- `الفضي & رسوم` — 0 hits.
- `البوابة & تسعير` — 0 hits.

#### Q0232 (near_miss)

ما تكلفة خدمة تنقل كبار السن عبر أوبر في فرنسا لكل كيلومتر؟

Closest related passage: itu_ageing_AR_p0022_0. The requested specific fact is not supplied.

- `Uber & فرنسا` — 0 hits.
- `أوبر & مسنين` — 0 hits.
- `النقل & كيلومتر` — 0 hits.

#### Q0233 (near_miss)

ما مقدار الزيادة المئوية في إنتاجية الشركات المصرية بعد توظيف مسنين عام 2024؟

Closest related passage: itu_ageing_AR_p0036_2. The requested specific fact is not supplied.

- `مصر & المسنين & إنتاجية` — 0 hits.
- `المصرية & كبار السن & إنتاج` — 0 hits.
- `2024 & العاملين & إنتاجية` — 0 hits.

#### Q0234 (near_miss)

كل كم شهر يجب تحديث معايير النفاذ الرقمي قانونياً في توصيات شمول كبار السن؟

Closest related passage: itu_ageing_AR_p0030_0. The requested specific fact is not supplied.

- `النفاذ & شهر & مراجعة` — 0 hits.
- `إمكانية الاستعمال & دورية` — 1 hits: `itu_ageing_AR_p0030_0`.
- `كبار السن & تحديث & قانون` — 0 hits.

#### Q0235 (near_miss)

كم طالباً ترك التعليم الثانوي في السودان خلال عام 2024؟

Closest related passage: unesco_mapping_report_AR_p0056_0. The requested specific fact is not supplied.

- `السودان & 2024 & تسرب` — 0 hits.
- `السودان & ترك & الثانوي` — 0 hits.
- `السودان & انقطاع & التعليم` — 0 hits.

#### Q0236 (near_miss)

ما الحجم العددي لعينة الأسر المطلوبة في المسح العربي الموحد لتكاليف التعليم؟

Closest related passage: unesdoc_gem2017_summary_AR_p0051_0. The requested specific fact is not supplied.

- `عينة & الأسر & الموحد` — 0 hits.
- `حجم العينة & التعليم` — 0 hits.
- `الإنفاق الأسري & عدد الأسر` — 0 hits.

#### Q0237 (near_miss)

ما مقدار انخفاض حوادث معاداة السامية بعد تطبيق تمارين التعلم الجماعي في المدارس النمساوية؟

Closest related passage: unesco_osce_guide_AR_p0038_0. The requested specific fact is not supplied.

- `النمسا & انخفاض & حوادث` — 0 hits.
- `التعلم الجماعي & السامية` — 0 hits.
- `النمساوية & تقييم & الكراهية` — 0 hits.

#### Q0238 (near_miss)

ما الدرجة الدنيا لاجتياز اختبار تأهيل المعلمين لتدريس الهولوكوست؟

Closest related passage: unesco_osce_guide_AR_p0054_0. The requested specific fact is not supplied.

- `الهولوكوست & اجتياز` — 0 hits.
- `المحرقة & اختبار & درجة` — 0 hits.
- `تأهيل المعلمين & نجاح` — 0 hits.

#### Q0239 (near_miss)

ما الحد العددي المقبول لاحتمال خطأ نظام ذكاء اصطناعي صحي كي يجيز استخدامه معيار اليونسكو؟

Closest related passage: unesdoc_ai_ethics_rec_AR_p0025_2. The requested specific fact is not supplied.

- `احتمال الخطأ & اليونسكو` — 0 hits.
- `الذكاء الاصطناعي & عتبة & صحي` — 0 hits.
- `معدل الخطأ & أخلاقيات` — 0 hits.

#### Q0240 (near_miss)

كم تبلغ الميزانية السنوية لتنفيذ توصية أخلاقيات الذكاء الاصطناعي في تونس؟

Closest related passage: unesdoc_ai_ethics_rec_AR_p0017_0. The requested specific fact is not supplied.

- `تونس & ميزانية & الذكاء` — 0 hits.
- `تونس & تمويل & الأخلاقيات` — 0 hits.
- `تونس & تكلفة & التوصية` — 0 hits.

#### Q0241 (near_miss)

ما قيمة الأموال المستردة من فساد تحويلات المدارس المصرية في عام 2022؟

Closest related passage: unesdoc_gem2017_summary_AR_p0013_1. The requested specific fact is not supplied.

- `مصر & 2022 & فساد` — 0 hits.
- `المصرية & استرداد & التعليم` — 0 hits.
- `أموال & مستردة & مدارس` — 0 hits.

#### Q0242 (near_miss)

ما نص استمارة قياس رضا المستفيدين من صندوق التعليم لا يمكنه الانتظار؟

Closest related passage: unesdoc_gem2017_summary_AR_p0050_1. The requested specific fact is not supplied.

- `الانتظار & رضا` — 3 hits: `who_10665_385155_p0094_2`, `who_10665_385155_p0177_1`, `who_10665_384647_p0099_0`.
- `الصندوق & استمارة & المستفيدين` — 0 hits.
- `التعليم & استبيان & رضا` — 0 hits.

#### Q0243 (near_miss)

ما طراز جهاز الطرد المركزي الذي تسبب في انقطاع هواء خزانة السلامة البيولوجية؟

Closest related passage: who_10665_374907_p0035_4. The requested specific fact is not supplied.

- `الطرد المركزي & طراز` — 0 hits.
- `خزانة & طراز الجهاز` — 0 hits.
- `centrifuge & model` — 0 hits.

#### Q0244 (near_miss)

ما الحد الأدنى لدرجة نجاح اختبار التدريب على السلامة البيولوجية قبل السماح بالعمل المختبري؟

Closest related passage: who_10665_374907_p0010_0. The requested specific fact is not supplied.

- `السلامة البيولوجية & درجة النجاح` — 0 hits.
- `المختبر & اجتياز & اختبار` — 0 hits.
- `تدريب & الحد الأدنى & درجات` — 1 hits: `who_10665_375305_p0061_4`.

#### Q0245 (near_miss)

ما سعر الترخيص السنوي لبرنامج CAD4TB بالإصدار السادس؟

Closest related passage: who_10665_375305_p0043_4. The requested specific fact is not supplied.

- `CAD4TB & سعر` — 0 hits.
- `CAD4TB & ترخيص & سنوي` — 0 hits.
- `Delft & تكلفة` — 1 hits: `who_10665_375305_p0043_4`.

#### Q0246 (near_miss)

ما قيمة عتبة qXR الموصى بها خصيصاً لتحري السل في مصر؟

Closest related passage: who_10665_375305_p0043_4. The requested specific fact is not supplied.

- `qXR & مصر` — 0 hits.
- `qXR & عتبة` — 0 hits.
- `مصر & معايرة & الحاسوب` — 0 hits.

#### Q0247 (near_miss)

ما متوسط أيام التأخير الفعلي لشحنات أزيثروميسين المتبرع بها إلى السودان عام 2023؟

Closest related passage: who_10665_375726_p0050_1. The requested specific fact is not supplied.

- `السودان & أزيثروميسين & تأخير` — 0 hits.
- `2023 & شحنات & أيام` — 0 hits.
- `التراخوما & السودان & تأخر` — 0 hits.

#### Q0248 (near_miss)

ما رقم الدفعة التي سُحبت من برازيكوانتيل بسبب عيب جودة في مصر؟

Closest related passage: who_10665_375726_p0010_0. The requested specific fact is not supplied.

- `برازيكوانتيل & دفعة` — 0 hits.
- `مصر & سحب & البلهارسيات` — 0 hits.
- `praziquantel & recall` — 0 hits.

#### Q0249 (near_miss)

ما متوسط زمن استجابة السلطات لبلاغات العنف عبر النظام البرتغالي الإلكتروني؟

Closest related passage: who_10665_375765_p0065_0. The requested specific fact is not supplied.

- `البرتغال & زمن الاستجابة` — 0 hits.
- `البرتغالي & دقائق` — 0 hits.
- `العنف & مدة الاستجابة` — 0 hits.

#### Q0250 (near_miss)

ما الاعتماد المالي السنوي لكل موظف لخدمات الصحة المهنية في باراغواي؟

Closest related passage: who_10665_375765_p0042_0. The requested specific fact is not supplied.

- `باراغواي & ميزانية` — 0 hits.
- `باراغواي & تكلفة & موظف` — 0 hits.
- `Paraguay & budget` — 0 hits.

#### Q0251 (near_miss)

ما اسم شركة الاستضافة وموقع الخادم الوطني لتطبيق الإنذار الوبائي في اليمن؟

Closest related passage: who_10665_376613_p0115_1. The requested specific fact is not supplied.

- `اليمن & خادم` — 0 hits.
- `اليمن & استضافة` — 0 hits.
- `الإنذار & مركز البيانات` — 0 hits.

#### Q0252 (near_miss)

ما الإصدار الأدنى لنظام أندرويد الذي يدعمه تطبيق الترصد الميداني؟

Closest related passage: who_10665_376613_p0115_1. The requested specific fact is not supplied.

- `أندرويد & إصدار` — 0 hits.
- `Android & version` — 0 hits.
- `الترصد & نظام التشغيل & الأدنى` — 0 hits.

#### Q0253 (near_miss)

ما رابط تنزيل النسخة العامة من تطبيق CLICK على متجر آبل؟

Closest related passage: who_10665_376816_p0077_2. The requested specific fact is not supplied.

- `CLICK & App Store` — 0 hits.
- `CLICK & تنزيل` — 0 hits.
- `CLICK & آبل` — 0 hits.

#### Q0254 (near_miss)

ما القيمة باليورو للغرامة على شركة التبغ في قضية Vype أمام محكمة نانتير؟

Closest related passage: who_10665_376816_p0083_2. The requested specific fact is not supplied.

- `نانتير & يورو` — 0 hits.
- `Vype & غرامة` — 0 hits.
- `نانتير & مبلغ` — 0 hits.

#### Q0255 (near_miss)

ما تكلفة التصنيع المباشرة بالدولار لكل كيلوغرام من النيكوتين الاصطناعي؟

Closest related passage: who_10665_379518_p0059_1. The requested specific fact is not supplied. Related passages give wholesale prices per litre or relative claims, not direct manufacturing cost per kilogram.

- `النيكوتين & كيلوغرام & تكلفة` — 0 hits.
- `النيكوتين الاصطناعي & سعر` — 5 hits: `who_10665_379518_p0053_2`, `who_10665_379518_p0055_0`, `who_10665_379518_p0055_1`, `who_10665_379518_p0055_2`, `who_10665_379518_p0059_1`.
- `synthetic nicotine & cost` — 0 hits.

#### Q0256 (near_miss)

ما التكلفة السنوية لصيانة نظام Osiris الهولندي لتسجيل السل؟

Closest related passage: who_10665_381125_p0080_1. The requested specific fact is not supplied.

- `Osiris & تكلفة` — 0 hits.
- `Osiris & صيانة` — 0 hits.
- `هولندا & ميزانية & السل` — 0 hits.

#### Q0257 (near_miss)

ما العلامة التجارية وموديل جهاز قوة القبضة الموصى به لتقييم تغذية المسنين؟

Closest related passage: who_10665_383109_p0091_2. The requested specific fact is not supplied.

- `قوة قبضة & موديل` — 0 hits.
- `مقياس قوة & شركة` — 0 hits.
- `dynamometer & model` — 0 hits.

#### Q0258 (near_miss)

ما رسوم الالتحاق ببرنامج بكالوريوس التمريض الحكومي في مصر لعام 2025؟

Closest related passage: who_10665_384647_p0082_0. The requested specific fact is not supplied.

- `مصر & 2025 & رسوم & التمريض` — 0 hits.
- `مصر & مصروفات & التمريض` — 0 hits.
- `بكالوريوس التمريض & تكلفة الالتحاق` — 0 hits.

#### Q0259 (near_miss)

ما الجهة المصرية المخولة بإصدار شهادة مزاولة مهنة العامل الصحي المجتمعي؟

Closest related passage: who_10665_387396_p0026_3. The requested specific fact is not supplied.

- `مصر & شهادة & العاملين الصحيين المجتمعيين` — 0 hits.
- `المصرية & ترخيص & المجتمعي` — 0 hits.
- `مزاولة & العامل الصحي` — 0 hits.

#### Q0260 (near_miss)

ما عدد مستشفيات إقليم شرق المتوسط التي فعّلت اتفاقات مساعدة متبادلة خلال زلزال تركيا عام 2023؟

Closest related passage: who_10665_386807_p0094_0. The requested specific fact is not supplied.

- `تركيا & 2023 & مساعدة متبادلة` — 0 hits.
- `زلزال & اتفاقات & مستشفيات` — 0 hits.
- `تركيا & عدد المستشفيات` — 0 hits.

#### Q0261 (near_miss)

ما رقم الهاتف الرسمي لطلب الدعم من معهد أونيل في شراكة الأمراض غير السارية؟

Closest related passage: who_emro_9789292740542_AR_p0031_2. The requested specific fact is not supplied.

- `أونيل & هاتف` — 0 hits.
- `جورج تاون & اتصال` — 0 hits.
- `O’Neill & telephone` — 0 hits.

#### Q0262 (near_miss)

ما الرسم بالجنيه المصري لتسجيل تصميم صناعي لدى المكتب المصري في عام 2025؟

Closest related passage: wipo_pub_498_1_AR_p0026_0. The requested specific fact is not supplied.

- `مصر & 2025 & تصميم & رسوم` — 0 hits.
- `المصري & جنيه & تصميم` — 0 hits.
- `تصميم صناعي & رسم التسجيل & مصر` — 0 hits.

#### Q0263 (near_miss)

ما مبلغ التعويض القضائي المعتاد عن انتهاك علامة تجارية في المحاكم الأردنية؟

Closest related passage: wipo_pub_900_1_AR_p0025_3. The requested specific fact is not supplied.

- `الأردن & تعويض & علامة` — 0 hits.
- `الأردنية & تعويض & تجارية` — 0 hits.
- `العلامة التجارية & مبلغ & محكمة` — 0 hits.

#### Q0264 (near_miss)

ما النموذج الرسمي المصري لطلب مهلة بعد كشف الاختراع في معرض تجاري؟

Closest related passage: wipo_pub_917_1_AR_p0032_0. The requested specific fact is not supplied.

- `المصري & نموذج & مهلة` — 0 hits.
- `مصر & كشف الاختراع` — 0 hits.
- `معرض تجاري & استمارة` — 0 hits.

#### Q0265 (near_miss)

كم بلغ رأس المال الذي منحته الحكومة لشركة LYS عند تأسيسها؟

Closest related passage: wipo_pub_961_AR_p0035_2. The requested specific fact is not supplied.

- `LYS & رأس المال` — 0 hits.
- `LYS & منحة` — 0 hits.
- `LYS & funding` — 0 hits.

#### Q0266 (out_of_corpus)

ما البروتوكول العملي لعزل فيروس حمى غرب النيل من عينات البعوض؟

In-domain question; the requested subject/detail was not found in the fixed corpus.

- `غرب النيل & عزل` — 0 hits.
- `West Nile & isolation` — 0 hits.
- `البعوض & استخلاص & فيروس` — 0 hits.

#### Q0267 (out_of_corpus)

كيف تُحسب جرعة دواء نوسينرسن للأطفال المصابين بضمور العضلات الشوكي؟

In-domain question; the requested subject/detail was not found in the fixed corpus.

- `نوسينرسن` — 0 hits.
- `nusinersen` — 0 hits.
- `ضمور العضلات الشوكي & جرعة` — 0 hits.

#### Q0268 (out_of_corpus)

ما معيار تشخيص متلازمة ألبورت بالتحليل الجيني؟

In-domain question; the requested subject/detail was not found in the fixed corpus.

- `ألبورت` — 0 hits.
- `Alport` — 0 hits.
- `اعتلال الكلية الوراثي & تحليل جيني` — 0 hits.

#### Q0269 (out_of_corpus)

كيف تُجرى معايرة جهاز تسلسل نانوبور للكشف عن مقاومة المضادات الحيوية؟

In-domain question; the requested subject/detail was not found in the fixed corpus.

- `نانوبور & معايرة` — 0 hits.
- `Nanopore & calibration` — 0 hits.
- `تسلسل المسام النانوية & مقاومة` — 0 hits.

#### Q0270 (out_of_corpus)

ما شروط صرف دواء ليكانيماب لمرضى ألزهايمر؟

In-domain question; the requested subject/detail was not found in the fixed corpus.

- `ليكانيماب` — 0 hits.
- `lecanemab` — 0 hits.
- `أجسام مضادة & أميلويد & صرف` — 0 hits.

#### Q0271 (out_of_corpus)

ما جدول اختبار الثبات المتسارع للقاحات الرنا المرسال عند التصنيع؟

In-domain question; the requested subject/detail was not found in the fixed corpus.

- `الرنا المرسال & الثبات` — 0 hits.
- `mRNA & stability` — 0 hits.
- `الحمض النووي الريبي المرسال & تصنيع` — 0 hits.

#### Q0272 (out_of_corpus)

كيف يُصمم مختبر محاكاة باستخدام الواقع اللمسي لتدريب جراحة الشبكية؟

In-domain question; the requested subject/detail was not found in the fixed corpus.

- `واقع لمسي & شبكية` — 0 hits.
- `haptic & retina` — 0 hits.
- `محاكاة & جراحة الشبكية` — 0 hits.

#### Q0273 (out_of_corpus)

ما أسلوب حساب تكلفة العلاج بالبروتون لسرطان الأطفال في مركز جديد؟

In-domain question; the requested subject/detail was not found in the fixed corpus.

- `العلاج بالبروتون & تكلفة` — 0 hits.
- `proton therapy & cost` — 0 hits.
- `حزم البروتون & سرطان الأطفال` — 0 hits.

#### Q0274 (out_of_corpus)

كيف تُحدَّد صلاحية عبوات الإنسولين المستنشق بعد فتحها؟

In-domain question; the requested subject/detail was not found in the fixed corpus.

- `الإنسولين المستنشق` — 0 hits.
- `inhaled insulin` — 0 hits.
- `أنسولين & استنشاق & صلاحية` — 0 hits.

#### Q0275 (out_of_corpus)

ما إجراءات فحص عينات السمك لكشف سم السيغواتوكسين قبل توزيعه؟

In-domain question; the requested subject/detail was not found in the fixed corpus.

- `السيغواتوكسين` — 0 hits.
- `ciguatoxin` — 0 hits.
- `التسمم السيغواتيري & فحص` — 0 hits.

#### Q0276 (out_of_corpus)

ما آلية تدقيق خوارزمية توزيع كلى المتبرعين اعتماداً على اختبار التطابق النسيجي؟

In-domain question; the requested subject/detail was not found in the fixed corpus.

- `توزيع الكلى & خوارزمية` — 0 hits.
- `kidney allocation` — 0 hits.
- `التطابق النسيجي & تدقيق` — 0 hits.

#### Q0277 (out_of_corpus)

كيف يُدرَّس خوارزم التحليل النحوي CYK لطلاب اللسانيات الحاسوبية؟

In-domain question; the requested subject/detail was not found in the fixed corpus.

- `CYK` — 0 hits.
- `التحليل النحوي & خوارزم` — 0 hits.
- `Cocke & Younger` — 0 hits.

#### Q0278 (out_of_corpus)

ما خطوات بناء مقرر جامعي لتعليم البرمجة بلغة Rust لذوي الإعاقة البصرية؟

In-domain question; the requested subject/detail was not found in the fixed corpus.

- `Rust & مقرر` — 0 hits.
- `رست & برمجة` — 0 hits.
- `البرمجة & استعارة الملكية` — 0 hits.

#### Q0279 (out_of_corpus)

كيف تُحسب موثوقية اختبار باستخدام نموذج راش متعدد الأوجه؟

In-domain question; the requested subject/detail was not found in the fixed corpus.

- `راش & متعدد الأوجه` — 0 hits.
- `many-facet Rasch` — 0 hits.
- `موثوقية & راش` — 0 hits.

#### Q0280 (out_of_corpus)

ما الفرق في تقدير التحصيل بين نموذج الاستجابة ثنائي المعلمة وثلاثيها؟

In-domain question; the requested subject/detail was not found in the fixed corpus.

- `ثنائي المعلمة` — 0 hits.
- `ثلاثي المعلمة` — 0 hits.
- `2PL & 3PL` — 0 hits.

#### Q0281 (out_of_corpus)

ما تصميم تجربة تعليمية لاختبار أثر تقنية التكرار المتباعد بخوارزمية SM-2؟

In-domain question; the requested subject/detail was not found in the fixed corpus.

- `SM-2` — 0 hits.
- `التكرار المتباعد` — 0 hits.
- `spaced repetition` — 0 hits.

#### Q0282 (out_of_corpus)

كيف يبني المعلم محللاً صرفياً بالأوزان لتحليل النصوص الأمهرية؟

In-domain question; the requested subject/detail was not found in the fixed corpus.

- `الأمهرية & صرفي` — 0 hits.
- `Amharic & morphology` — 0 hits.
- `الأمهرية & أوزان` — 0 hits.

#### Q0283 (out_of_corpus)

ما طريقة اشتقاق تحديثات التعلم المعزز في مقرر يتناول خوارزمية PPO؟

In-domain question; the requested subject/detail was not found in the fixed corpus.

- `PPO` — 0 hits.
- `proximal policy` — 0 hits.
- `التعلم المعزز & اشتقاق` — 0 hits.

#### Q0284 (out_of_corpus)

ما معيار توثيق الشارات التعليمية وفق مواصفة Open Badges 3.0؟

In-domain question; the requested subject/detail was not found in the fixed corpus.

- `Open Badges` — 0 hits.
- `الشارات المفتوحة` — 0 hits.
- `badges & 3.0` — 0 hits.

#### Q0285 (out_of_corpus)

كيف تُستخدم مصفوفة Q في تصميم اختبار تشخيص معرفي للرياضيات؟

In-domain question; the requested subject/detail was not found in the fixed corpus.

- `مصفوفة Q` — 0 hits.
- `Q-matrix` — 0 hits.
- `تشخيص معرفي & اختبار` — 0 hits.

#### Q0286 (out_of_corpus)

ما خطوات اختبار تميز صنف قمح وتجانسه وثباته لطلب حمايته بحقوق مستولد النباتات؟

In-domain question; the requested subject/detail was not found in the fixed corpus.

- `قمح & تجانس` — 0 hits.
- `DUS & wheat` — 0 hits.
- `اختبار التميز & نبات` — 0 hits.

#### Q0287 (out_of_corpus)

كيف تُقيَّم أصالة طوبوغرافيا رقاقة كمومية لأغراض تسجيلها؟

In-domain question; the requested subject/detail was not found in the fixed corpus.

- `رقاقة كمومية` — 0 hits.
- `طوبوغرافيا & كمومية` — 0 hits.
- `quantum & topography` — 0 hits.

#### Q0288 (out_of_corpus)

ما قواعد إسناد حقوق نسخة رقمية غير قابلة للاستبدال في لعبة بلوكتشين؟

In-domain question; the requested subject/detail was not found in the fixed corpus.

- `NFT & لعبة` — 0 hits.
- `رمز غير قابل للاستبدال` — 0 hits.
- `بلوكتشين & حقوق` — 0 hits.

#### Q0289 (out_of_corpus)

كيف تُحسم منازعة ملكية اسم نبات محمي عند تسويق شتلاته بالاستنساخ؟

In-domain question; the requested subject/detail was not found in the fixed corpus.

- `شتلات & استنساخ & ملكية` — 0 hits.
- `حقوق مستولدي النباتات & نزاع` — 0 hits.
- `plant breeders & dispute` — 0 hits.

#### Q0290 (out_of_corpus)

ما طريقة تقويم براءة تقنية تصحيح الأخطاء السطحية في الحوسبة الكمومية؟

In-domain question; the requested subject/detail was not found in the fixed corpus.

- `تصحيح الأخطاء السطحية` — 0 hits.
- `surface code & patent` — 0 hits.
- `الحوسبة الكمومية & تقويم` — 0 hits.

#### Q0291 (out_of_corpus)

ما شروط حماية نماذج ثلاثية الأبعاد مستخرجة من مسح أثري بالليدار؟

In-domain question; the requested subject/detail was not found in the fixed corpus.

- `ليدار & أثري` — 0 hits.
- `LiDAR & archaeological` — 0 hits.
- `مسح أثري & حماية` — 0 hits.

#### Q0292 (out_of_corpus)

كيف تُنفَّذ مطالبة ترخيص عبر تجمع براءات ترميز الفيديو VVC؟

In-domain question; the requested subject/detail was not found in the fixed corpus.

- `VVC` — 0 hits.
- `ترميز الفيديو & تجمع` — 0 hits.
- `versatile video coding` — 0 hits.

#### Q0293 (out_of_corpus)

ما آلية ترخيص مجموعات بيانات الجينوم الاصطناعي للاستخدام التجاري؟

In-domain question; the requested subject/detail was not found in the fixed corpus.

- `الجينوم الاصطناعي & ترخيص` — 0 hits.
- `synthetic genome & licence` — 0 hits.
- `بيانات جينومية & تجاري` — 0 hits.

#### Q0294 (out_of_corpus)

كيف تُضبط لوحة مفاتيح برايل متعددة الخلايا للعمل مع بروتوكول HID؟

In-domain question; the requested subject/detail was not found in the fixed corpus.

- `برايل & HID` — 0 hits.
- `braille & HID` — 0 hits.
- `لوحة مفاتيح & متعددة الخلايا` — 0 hits.

#### Q0295 (out_of_corpus)

ما مواصفات ترميز إشارات المرور المسموعة عبر بروتوكول Bluetooth LE Audio؟

In-domain question; the requested subject/detail was not found in the fixed corpus.

- `LE Audio` — 0 hits.
- `Bluetooth & إشارات المرور` — 0 hits.
- `إشارات المرور & بلوتوث` — 0 hits.

#### Q0296 (out_of_corpus)

كيف تقاس دقة تحسس وضع الرأس في جهاز واقع افتراضي مخصص لإعادة التأهيل؟

In-domain question; the requested subject/detail was not found in the fixed corpus.

- `وضع الرأس & واقع افتراضي` — 0 hits.
- `head tracking & rehabilitation` — 0 hits.
- `إعادة التأهيل & تحسس` — 0 hits.

#### Q0297 (out_of_corpus)

ما بروتوكول توصيل أجهزة السمع باجتماعات الويب باستخدام Auracast؟

In-domain question; the requested subject/detail was not found in the fixed corpus.

- `Auracast` — 0 hits.
- `أورا كاست` — 0 hits.
- `أجهزة السمع & اجتماعات الويب` — 0 hits.

#### Q0298 (out_of_corpus)

كيف تُصمم خريطة لمسية قابلة للطباعة للمترو وفق مواصفة SVG؟

In-domain question; the requested subject/detail was not found in the fixed corpus.

- `SVG & لمسية` — 0 hits.
- `خريطة لمسية & مترو` — 0 hits.
- `tactile map & subway` — 0 hits.

#### Q0299 (out_of_corpus)

ما الحد الأدنى لتواتر تحديث أجهزة تتبع العين عند التحكم البديل بالحاسوب؟

In-domain question; the requested subject/detail was not found in the fixed corpus.

- `تتبع العين & تواتر` — 0 hits.
- `eye tracking & frequency` — 0 hits.
- `تعقب العين & هرتز` — 0 hits.

#### Q0300 (out_of_corpus)

كيف تُختبر دقة توليد وصف صوتي تلقائي للصور الطبية ثلاثية الأبعاد؟

In-domain question; the requested subject/detail was not found in the fixed corpus.

- `وصف صوتي & صور طبية` — 0 hits.
- `medical image & audio description` — 0 hits.
- `وصف سمعي & ثلاثية الأبعاد` — 0 hits.

## Excluded candidate passages

203 distinct passages were excluded. This is a log of actual automatic/manual exclusions, not a claim that every unselected passage was unsuitable. Unselected readable candidates were simply not needed.

| Passage | Reason |
|---|---|
| itu_ageing_AR_p0011_2 | Jumbled numeric clauses and truncated comparison. |
| itu_ageing_AR_p0011_4 | Jumbled numeric clauses and visibly damaged word order. |
| itu_ageing_AR_p0017_0 | fewer than 60 source words |
| unesco_mapping_report_AR_p0008_1 | Predominantly table cells, numerical listings, or table of contents. |
| unesco_mapping_report_AR_p0025_1 | Predominantly table cells, numerical listings, or table of contents. |
| unesco_mapping_report_AR_p0033_0 | Predominantly table cells, numerical listings, or table of contents. |
| unesco_mapping_report_AR_p0037_1 | Table cells dominate and context of the named strategy is incomplete. |
| unesco_mapping_report_AR_p0041_0 | Predominantly table cells, numerical listings, or table of contents. |
| unesco_mapping_report_AR_p0051_2 | Predominantly table cells, numerical listings, or table of contents. |
| unesco_mapping_report_AR_p0053_0 | Predominantly table cells, numerical listings, or table of contents. |
| unesco_mapping_report_AR_p0053_2 | Predominantly table cells, numerical listings, or table of contents. |
| unesco_mapping_report_AR_p0055_0 | Predominantly table cells, numerical listings, or table of contents. |
| unesco_mapping_report_AR_p0056_3 | Predominantly table cells, numerical listings, or table of contents. |
| unesco_mapping_report_AR_p0057_0 | Predominantly table cells, numerical listings, or table of contents. |
| unesco_osce_guide_AR_p0031_2 | Predominantly references, citations and URLs. |
| unesco_osce_guide_AR_p0053_2 | Predominantly references, citations and URLs. |
| unesco_osce_guide_AR_p0056_2 | Predominantly references, citations and URLs. |
| unesdoc_ai_ethics_rec_AR_p0001_2 | Multiple visible extraction defects, split words or damaged ligatures; not used as evidence. |
| unesdoc_ai_ethics_rec_AR_p0002_2 | Multiple visible extraction defects, split words or damaged ligatures; not used as evidence. |
| unesdoc_ai_ethics_rec_AR_p0007_0 | Multiple visible extraction defects, split words or damaged ligatures; not used as evidence. |
| unesdoc_ai_ethics_rec_AR_p0007_2 | Multiple visible extraction defects, split words or damaged ligatures; not used as evidence. |
| unesdoc_ai_ethics_rec_AR_p0009_0 | Multiple visible extraction defects, split words or damaged ligatures; not used as evidence. |
| unesdoc_ai_ethics_rec_AR_p0011_4 | Multiple visible extraction defects, split words or damaged ligatures; not used as evidence. |
| unesdoc_ai_ethics_rec_AR_p0012_1 | Multiple visible extraction defects, split words or damaged ligatures; not used as evidence. |
| unesdoc_ai_ethics_rec_AR_p0016_0 | Multiple visible extraction defects, split words or damaged ligatures; not used as evidence. |
| unesdoc_ai_ethics_rec_AR_p0017_1 | Multiple visible extraction defects, split words or damaged ligatures; not used as evidence. |
| unesdoc_ai_ethics_rec_AR_p0020_1 | Multiple visible extraction defects, split words or damaged ligatures; not used as evidence. |
| unesdoc_ai_ethics_rec_AR_p0027_0 | Multiple visible extraction defects, split words or damaged ligatures; not used as evidence. |
| unesdoc_ai_ethics_rec_AR_p0027_2 | Multiple visible extraction defects, split words or damaged ligatures; not used as evidence. |
| unesdoc_gem2017_summary_AR_p0011_1 | Several visibly broken words, missing letters or jumbled extraction. |
| unesdoc_gem2017_summary_AR_p0011_3 | Several visibly broken words, missing letters or jumbled extraction. |
| unesdoc_gem2017_summary_AR_p0012_3 | Several visibly broken words, missing letters or jumbled extraction. |
| unesdoc_gem2017_summary_AR_p0013_1 | Several visibly broken words, missing letters or jumbled extraction. |
| unesdoc_gem2017_summary_AR_p0017_1 | Several visibly broken words, missing letters or jumbled extraction. |
| unesdoc_gem2017_summary_AR_p0019_4 | Several visibly broken words, missing letters or jumbled extraction. |
| unesdoc_gem2017_summary_AR_p0023_0 | Several visibly broken words, missing letters or jumbled extraction. |
| unesdoc_gem2017_summary_AR_p0029_1 | Several visibly broken words, missing letters or jumbled extraction. |
| unesdoc_gem2017_summary_AR_p0039_5 | Several visibly broken words, missing letters or jumbled extraction. |
| unesdoc_gem2017_summary_AR_p0045_1 | Several visibly broken words, missing letters or jumbled extraction. |
| unesdoc_gem2017_summary_AR_p0051_0 | Several visibly broken words, missing letters or jumbled extraction. |
| unesdoc_gem2017_summary_AR_p0052_2 | Several visibly broken words, missing letters or jumbled extraction. |
| unesdoc_gem2017_summary_AR_p0060_0 | exact duplicate of ['bayan_unesdoc_gem2017_summary_AR.pdf', 1] |
| unesdoc_gem2017_summary_AR_p0060_1 | exact duplicate of ['bayan_unesdoc_gem2017_summary_AR.pdf', 1] |
| unesdoc_gem2017_summary_AR_p0060_2 | exact duplicate of ['bayan_unesdoc_gem2017_summary_AR.pdf', 1] |
| who_10665_374907_p0043_0 | Jumbled clauses, multiple extraction defects, or numeric table without reliable context. |
| who_10665_374907_p0078_3 | Jumbled clauses, multiple extraction defects, or numeric table without reliable context. |
| who_10665_374907_p0099_2 | Jumbled clauses, multiple extraction defects, or numeric table without reliable context. |
| who_10665_374907_p0106_0 | Jumbled clauses, multiple extraction defects, or numeric table without reliable context. |
| who_10665_374907_p0110_3 | Jumbled clauses, multiple extraction defects, or numeric table without reliable context. |
| who_10665_374907_p0119_2 | Jumbled clauses, multiple extraction defects, or numeric table without reliable context. |
| who_10665_375305_p0004_2 | Multiple broken words, jumbled clauses, reference/contents material, or numeric/flow-chart cells; rejected on visual inspection. |
| who_10665_375305_p0004_3 | Multiple broken words, jumbled clauses, reference/contents material, or numeric/flow-chart cells; rejected on visual inspection. |
| who_10665_375305_p0009_3 | Multiple broken words, jumbled clauses, reference/contents material, or numeric/flow-chart cells; rejected on visual inspection. |
| who_10665_375305_p0010_0 | Multiple broken words, jumbled clauses, reference/contents material, or numeric/flow-chart cells; rejected on visual inspection. |
| who_10665_375305_p0010_2 | Multiple broken words, jumbled clauses, reference/contents material, or numeric/flow-chart cells; rejected on visual inspection. |
| who_10665_375305_p0010_4 | Multiple broken words, jumbled clauses, reference/contents material, or numeric/flow-chart cells; rejected on visual inspection. |
| who_10665_375305_p0012_0 | Multiple broken words, jumbled clauses, reference/contents material, or numeric/flow-chart cells; rejected on visual inspection. |
| who_10665_375305_p0013_3 | Multiple broken words, jumbled clauses, reference/contents material, or numeric/flow-chart cells; rejected on visual inspection. |
| who_10665_375305_p0014_0 | Multiple broken words, jumbled clauses, reference/contents material, or numeric/flow-chart cells; rejected on visual inspection. |
| who_10665_375305_p0020_2 | Multiple broken words, jumbled clauses, reference/contents material, or numeric/flow-chart cells; rejected on visual inspection. |
| who_10665_375305_p0021_2 | Multiple broken words, jumbled clauses, reference/contents material, or numeric/flow-chart cells; rejected on visual inspection. |
| who_10665_375305_p0026_1 | Multiple broken words, jumbled clauses, reference/contents material, or numeric/flow-chart cells; rejected on visual inspection. |
| who_10665_375305_p0027_0 | Multiple broken words, jumbled clauses, reference/contents material, or numeric/flow-chart cells; rejected on visual inspection. |
| who_10665_375305_p0027_1 | Multiple broken words, jumbled clauses, reference/contents material, or numeric/flow-chart cells; rejected on visual inspection. |
| who_10665_375305_p0027_2 | Multiple broken words, jumbled clauses, reference/contents material, or numeric/flow-chart cells; rejected on visual inspection. |
| who_10665_375305_p0028_0 | Multiple broken words, jumbled clauses, reference/contents material, or numeric/flow-chart cells; rejected on visual inspection. |
| who_10665_375305_p0029_2 | Multiple broken words, jumbled clauses, reference/contents material, or numeric/flow-chart cells; rejected on visual inspection. |
| who_10665_375305_p0032_1 | Multiple broken words, jumbled clauses, reference/contents material, or numeric/flow-chart cells; rejected on visual inspection. |
| who_10665_375305_p0032_2 | Multiple broken words, jumbled clauses, reference/contents material, or numeric/flow-chart cells; rejected on visual inspection. |
| who_10665_375305_p0034_3 | Multiple broken words, jumbled clauses, reference/contents material, or numeric/flow-chart cells; rejected on visual inspection. |
| who_10665_375305_p0036_2 | Multiple broken words, jumbled clauses, reference/contents material, or numeric/flow-chart cells; rejected on visual inspection. |
| who_10665_375305_p0037_2 | Multiple broken words, jumbled clauses, reference/contents material, or numeric/flow-chart cells; rejected on visual inspection. |
| who_10665_375305_p0037_4 | Multiple broken words, jumbled clauses, reference/contents material, or numeric/flow-chart cells; rejected on visual inspection. |
| who_10665_375305_p0041_1 | Multiple broken words, jumbled clauses, reference/contents material, or numeric/flow-chart cells; rejected on visual inspection. |
| who_10665_375305_p0042_1 | Multiple broken words, jumbled clauses, reference/contents material, or numeric/flow-chart cells; rejected on visual inspection. |
| who_10665_375305_p0042_2 | Multiple broken words, jumbled clauses, reference/contents material, or numeric/flow-chart cells; rejected on visual inspection. |
| who_10665_375305_p0042_3 | Multiple broken words, jumbled clauses, reference/contents material, or numeric/flow-chart cells; rejected on visual inspection. |
| who_10665_375305_p0044_0 | Multiple broken words, jumbled clauses, reference/contents material, or numeric/flow-chart cells; rejected on visual inspection. |
| who_10665_375305_p0044_3 | Multiple broken words, jumbled clauses, reference/contents material, or numeric/flow-chart cells; rejected on visual inspection. |
| who_10665_375305_p0045_1 | Multiple broken words, jumbled clauses, reference/contents material, or numeric/flow-chart cells; rejected on visual inspection. |
| who_10665_375305_p0046_2 | Multiple broken words, jumbled clauses, reference/contents material, or numeric/flow-chart cells; rejected on visual inspection. |
| who_10665_375305_p0046_3 | Multiple broken words, jumbled clauses, reference/contents material, or numeric/flow-chart cells; rejected on visual inspection. |
| who_10665_375305_p0046_4 | Multiple broken words, jumbled clauses, reference/contents material, or numeric/flow-chart cells; rejected on visual inspection. |
| who_10665_375305_p0047_0 | Multiple broken words, jumbled clauses, reference/contents material, or numeric/flow-chart cells; rejected on visual inspection. |
| who_10665_375305_p0047_1 | Multiple broken words, jumbled clauses, reference/contents material, or numeric/flow-chart cells; rejected on visual inspection. |
| who_10665_375305_p0047_2 | Multiple broken words, jumbled clauses, reference/contents material, or numeric/flow-chart cells; rejected on visual inspection. |
| who_10665_375305_p0048_2 | Multiple broken words, jumbled clauses, reference/contents material, or numeric/flow-chart cells; rejected on visual inspection. |
| who_10665_375305_p0049_0 | Multiple broken words, jumbled clauses, reference/contents material, or numeric/flow-chart cells; rejected on visual inspection. |
| who_10665_375305_p0051_0 | Multiple broken words, jumbled clauses, reference/contents material, or numeric/flow-chart cells; rejected on visual inspection. |
| who_10665_375305_p0051_3 | Multiple broken words, jumbled clauses, reference/contents material, or numeric/flow-chart cells; rejected on visual inspection. |
| who_10665_375305_p0053_0 | Multiple broken words, jumbled clauses, reference/contents material, or numeric/flow-chart cells; rejected on visual inspection. |
| who_10665_375305_p0053_2 | Multiple broken words, jumbled clauses, reference/contents material, or numeric/flow-chart cells; rejected on visual inspection. |
| who_10665_375305_p0053_3 | Multiple broken words, jumbled clauses, reference/contents material, or numeric/flow-chart cells; rejected on visual inspection. |
| who_10665_375305_p0061_4 | Multiple broken words, jumbled clauses, reference/contents material, or numeric/flow-chart cells; rejected on visual inspection. |
| who_10665_375305_p0063_0 | Multiple broken words, jumbled clauses, reference/contents material, or numeric/flow-chart cells; rejected on visual inspection. |
| who_10665_375305_p0063_1 | Multiple broken words, jumbled clauses, reference/contents material, or numeric/flow-chart cells; rejected on visual inspection. |
| who_10665_375305_p0065_2 | Multiple broken words, jumbled clauses, reference/contents material, or numeric/flow-chart cells; rejected on visual inspection. |
| who_10665_375305_p0067_0 | Multiple broken words, jumbled clauses, reference/contents material, or numeric/flow-chart cells; rejected on visual inspection. |
| who_10665_375305_p0067_4 | Multiple broken words, jumbled clauses, reference/contents material, or numeric/flow-chart cells; rejected on visual inspection. |
| who_10665_375305_p0069_3 | Multiple broken words, jumbled clauses, reference/contents material, or numeric/flow-chart cells; rejected on visual inspection. |
| who_10665_375305_p0076_0 | fewer than 60 source words |
| who_10665_375305_p0077_0 | Multiple broken words, jumbled clauses, reference/contents material, or numeric/flow-chart cells; rejected on visual inspection. |
| who_10665_375305_p0078_0 | Multiple broken words, jumbled clauses, reference/contents material, or numeric/flow-chart cells; rejected on visual inspection. |
| who_10665_375305_p0079_0 | Multiple broken words, jumbled clauses, reference/contents material, or numeric/flow-chart cells; rejected on visual inspection. |
| who_10665_375305_p0080_0 | fewer than 60 source words |
| who_10665_375305_p0082_0 | Multiple broken words, jumbled clauses, reference/contents material, or numeric/flow-chart cells; rejected on visual inspection. |
| who_10665_375305_p0083_0 | Multiple broken words, jumbled clauses, reference/contents material, or numeric/flow-chart cells; rejected on visual inspection. |
| who_10665_375305_p0084_0 | fewer than 60 source words |
| who_10665_375305_p0085_0 | Multiple broken words, jumbled clauses, reference/contents material, or numeric/flow-chart cells; rejected on visual inspection. |
| who_10665_375305_p0087_1 | Multiple broken words, jumbled clauses, reference/contents material, or numeric/flow-chart cells; rejected on visual inspection. |
| who_10665_375305_p0088_0 | Multiple broken words, jumbled clauses, reference/contents material, or numeric/flow-chart cells; rejected on visual inspection. |
| who_10665_375305_p0089_0 | Multiple broken words, jumbled clauses, reference/contents material, or numeric/flow-chart cells; rejected on visual inspection. |
| who_10665_375305_p0101_0 | Multiple broken words, jumbled clauses, reference/contents material, or numeric/flow-chart cells; rejected on visual inspection. |
| who_10665_375726_p0048_0 | Dislocated table headings and incomplete roles; not usable evidence. |
| who_10665_375726_p0116_0 | Numeric waste-disposal form, not narrative evidence. |
| who_10665_375765_p0014_0 | Dislocated list items, reference-heavy material or jumbled clauses. |
| who_10665_375765_p0016_0 | Dislocated list items, reference-heavy material or jumbled clauses. |
| who_10665_375765_p0028_1 | Dislocated list items, reference-heavy material or jumbled clauses. |
| who_10665_375765_p0034_1 | Dislocated list items, reference-heavy material or jumbled clauses. |
| who_10665_375765_p0035_2 | Dislocated list items, reference-heavy material or jumbled clauses. |
| who_10665_375765_p0038_1 | Dislocated list items, reference-heavy material or jumbled clauses. |
| who_10665_375765_p0044_1 | Dislocated list items, reference-heavy material or jumbled clauses. |
| who_10665_375765_p0066_1 | Dislocated list items, reference-heavy material or jumbled clauses. |
| who_10665_375765_p0069_1 | Dislocated list items, reference-heavy material or jumbled clauses. |
| who_10665_375765_p0083_0 | Dislocated list items, reference-heavy material or jumbled clauses. |
| who_10665_375765_p0110_2 | Dislocated list items, reference-heavy material or jumbled clauses. |
| who_10665_375765_p0122_2 | Dislocated list items, reference-heavy material or jumbled clauses. |
| who_10665_376613_p0004_3 | Contents/copyright, dislocated table cells, or damaged clinical definition. |
| who_10665_376613_p0005_0 | Contents/copyright, dislocated table cells, or damaged clinical definition. |
| who_10665_376613_p0082_0 | fewer than 60 source words |
| who_10665_376613_p0111_0 | fewer than 60 source words |
| who_10665_376613_p0153_0 | Contents/copyright, dislocated table cells, or damaged clinical definition. |
| who_10665_376613_p0193_0 | fewer than 60 source words |
| who_10665_376613_p0201_1 | Contents/copyright, dislocated table cells, or damaged clinical definition. |
| who_10665_376816_p0039_1 | Dislocated age thresholds and incomplete statutory clauses. |
| who_10665_376816_p0040_2 | Mixed table fragments and truncated legal example. |
| who_10665_376816_p0096_2 | Predominantly references and bibliographic text. |
| who_10665_379518_p0030_1 | Jumbled numeric or technical clauses and uncertain extraction order. |
| who_10665_379518_p0080_3 | Jumbled numeric or technical clauses and uncertain extraction order. |
| who_10665_379518_p0119_1 | Jumbled numeric or technical clauses and uncertain extraction order. |
| who_10665_379518_p0119_2 | Jumbled numeric or technical clauses and uncertain extraction order. |
| who_10665_379518_p0119_3 | Jumbled numeric or technical clauses and uncertain extraction order. |
| who_10665_381125_p0005_0 | Predominantly references, numeric cells, contents, or dislocated diagram/date clauses. |
| who_10665_381125_p0011_0 | Predominantly references, numeric cells, contents, or dislocated diagram/date clauses. |
| who_10665_381125_p0014_4 | Predominantly references, numeric cells, contents, or dislocated diagram/date clauses. |
| who_10665_381125_p0069_3 | Predominantly references, numeric cells, contents, or dislocated diagram/date clauses. |
| who_10665_381125_p0078_0 | Predominantly references, numeric cells, contents, or dislocated diagram/date clauses. |
| who_10665_381125_p0080_1 | Predominantly references, numeric cells, contents, or dislocated diagram/date clauses. |
| who_10665_381125_p0083_1 | Predominantly references, numeric cells, contents, or dislocated diagram/date clauses. |
| who_10665_383109_p0044_1 | Dislocated intervention numbering and visibly damaged words. |
| who_10665_383109_p0091_2 | Displaced anthropometric threshold; numeric answer unsafe to use. |
| who_10665_384647_p0005_13 | Numeric table, contents, dislocated quantitative clauses, or multiple extraction defects. |
| who_10665_384647_p0009_0 | fewer than 60 source words |
| who_10665_384647_p0023_0 | Numeric table, contents, dislocated quantitative clauses, or multiple extraction defects. |
| who_10665_384647_p0045_1 | Numeric table, contents, dislocated quantitative clauses, or multiple extraction defects. |
| who_10665_384647_p0051_0 | Numeric table, contents, dislocated quantitative clauses, or multiple extraction defects. |
| who_10665_384647_p0064_2 | Numeric table, contents, dislocated quantitative clauses, or multiple extraction defects. |
| who_10665_384647_p0082_0 | Numeric table, contents, dislocated quantitative clauses, or multiple extraction defects. |
| who_10665_384647_p0096_0 | Numeric table, contents, dislocated quantitative clauses, or multiple extraction defects. |
| who_10665_384647_p0123_0 | fewer than 60 source words |
| who_10665_384647_p0141_1 | Numeric table, contents, dislocated quantitative clauses, or multiple extraction defects. |
| who_10665_384647_p0158_1 | Numeric table, contents, dislocated quantitative clauses, or multiple extraction defects. |
| who_10665_385155_p0073_2 | Multiple damaged words or dislocated training instructions. |
| who_10665_385155_p0099_0 | fewer than 60 source words |
| who_10665_385155_p0197_0 | Multiple damaged words or dislocated training instructions. |
| who_10665_385155_p0205_0 | Multiple damaged words or dislocated training instructions. |
| who_10665_385155_p0224_0 | fewer than 60 source words |
| who_10665_385155_p0231_1 | Multiple damaged words or dislocated training instructions. |
| who_10665_385155_p0242_1 | Multiple damaged words or dislocated training instructions. |
| who_10665_385155_p0252_0 | fewer than 60 source words |
| who_10665_385155_p0253_0 | Multiple damaged words or dislocated training instructions. |
| who_10665_385155_p0272_2 | Multiple damaged words or dislocated training instructions. |
| who_10665_385155_p0280_0 | Multiple damaged words or dislocated training instructions. |
| who_10665_386807_p0010_0 | fewer than 60 source words |
| who_10665_386807_p0034_0 | fewer than 60 source words |
| who_10665_386807_p0050_2 | Broken ligatures and dislocated verbs. |
| who_10665_386807_p0081_0 | Jumbled activation table and multiple extraction defects. |
| who_10665_387396_p0024_0 | Mostly table of contents / curriculum outline. |
| who_emro_9789292740542_AR_p0032_1 | Multiple displaced numeric clauses; its provisional question was replaced. |
| who_emro_9789292740542_AR_p0048_4 | Several dislocated clauses including a separated negation; its provisional questions were replaced. |
| who_emro_9789292740542_AR_p0071_1 | Multiple displaced clinical clauses and truncated treatment statistics. |
| who_emro_9789292740542_AR_p0109_0 | Jumbled country percentages and incomplete quantitative claims. |
| wipo_pub_498_1_AR_p0005_1 | Table of contents. |
| wipo_pub_498_1_AR_p0012_0 | fewer than 60 source words |
| wipo_pub_498_1_AR_p0017_2 | Dislocated labels and multiple broken word joins in application requirements. |
| wipo_pub_900_1_AR_p0009_1 | Reference-heavy, dislocated labels, or broken extraction; not used as evidence. |
| wipo_pub_900_1_AR_p0032_2 | Reference-heavy, dislocated labels, or broken extraction; not used as evidence. |
| wipo_pub_900_1_AR_p0033_1 | Reference-heavy, dislocated labels, or broken extraction; not used as evidence. |
| wipo_pub_900_1_AR_p0034_0 | Reference-heavy, dislocated labels, or broken extraction; not used as evidence. |
| wipo_pub_900_1_AR_p0035_2 | Reference-heavy, dislocated labels, or broken extraction; not used as evidence. |
| wipo_pub_900_1_AR_p0042_2 | Reference-heavy, dislocated labels, or broken extraction; not used as evidence. |
| wipo_pub_900_1_AR_p0059_0 | Reference-heavy, dislocated labels, or broken extraction; not used as evidence. |
| wipo_pub_917_1_AR_p0012_0 | Dislocated clauses, figure fragments or broken labels. |
| wipo_pub_917_1_AR_p0022_3 | Dislocated clauses, figure fragments or broken labels. |
| wipo_pub_917_1_AR_p0044_1 | Dislocated clauses, figure fragments or broken labels. |
| wipo_pub_917_1_AR_p0067_2 | Dislocated clauses, figure fragments or broken labels. |
| wipo_pub_917_1_AR_p0067_3 | Dislocated clauses, figure fragments or broken labels. |
| wipo_pub_961_AR_p0005_0 | Timeline/contents, jumbled numeric text, or predominantly references. |
| wipo_pub_961_AR_p0013_1 | Timeline/contents, jumbled numeric text, or predominantly references. |
| wipo_pub_961_AR_p0020_2 | Timeline/contents, jumbled numeric text, or predominantly references. |
| wipo_pub_961_AR_p0026_0 | Timeline/contents, jumbled numeric text, or predominantly references. |
| wipo_pub_961_AR_p0029_0 | Timeline/contents, jumbled numeric text, or predominantly references. |
| wipo_pub_961_AR_p0031_1 | Timeline/contents, jumbled numeric text, or predominantly references. |

## Review guidance

Reviewers should accept, edit or reject each row in the CSV, concentrating on semantic sufficiency, minimal evidence boundaries, near-miss absence and historical scoping. Partial corroboration is supplementary: the primary exact spans are the answer-writing basis. Normalization deliberately does not repair source spelling or infer missing words. The report distinguishes mechanical checks from semantic judgments; neither replaces an independent Arabic-speaking reviewer.
