# ThaiAEC-Bench — Design Document

**วันที่:** 2026-07-13
**สถานะ:** รอ review
**เป้าหมาย:** Benchmark สาธารณะสำหรับวัดความสามารถ Vision-Language Models ในการอ่านแบบก่อสร้างไทย อ้างอิงบริบทมาตรฐาน วสท./กฎหมายควบคุมอาคารไทย

---

## 1. ภาพรวมและเป้าหมาย

Replicate แนวทางของ [AECV-Bench](https://github.com/AECFoundry/AECV-Bench) (upstream) กับแบบก่อสร้างไทย โดยใช้**แนวทาง C**: ยืมโค้ด runner ของต้นฉบับ (vendored) แต่ออกแบบ dataset schema ใหม่เป็นของเราเอง

**การตัดสินใจหลักที่ล็อกแล้ว:**

| ประเด็น | การตัดสินใจ |
|---|---|
| เป้าหมาย | Benchmark สาธารณะของวงการ AEC ไทย |
| แหล่งข้อมูล | แบบบ้านสาธารณะของรัฐ + โปรเจกต์จริง/พาร์ทเนอร์ + synthetic |
| ขอบเขต | Phase 1: replicate 2 tasks เดิม / Phase 2: compliance วสท./กฎกระทรวง |
| ภาษา QA | สองภาษา ไทย + อังกฤษ (คำถามเดียวกันรันทั้ง 2 ภาษา) |
| Ground truth | AI pre-annotate → ทีมกรอง → ผู้เชี่ยวชาญ (กว./กส.) ตรวจรอบสุดท้าย |
| โครงสร้างโค้ด | Fork/vendor runner จาก AECV-Bench + adapter แปลง dataset |

**เหตุผลแนวทาง C:** ทรัพย์สินจริงของ benchmark สาธารณะคือ dataset ที่ annotate โดยผู้เชี่ยวชาญ ไม่ใช่โค้ด — ลงทุนออกแบบ schema ให้รองรับอนาคต (สองภาษา, compliance, versioning) ตั้งแต่แรก ส่วนโค้ดรันเทสต์ยืมของเดิมที่พิสูจน์แล้ว

---

## 2. Dataset Design

**ชื่อชั่วคราว:** `ThaiAEC-Bench`
**เผยแพร่:** Hugging Face Dataset (หลัก) + GitHub repo (โค้ด)

### 2.1 Schema ต่อ 1 แปลน (1 record = 1 drawing sheet)

```json
{
  "image_id": "TH-0001",
  "image": "PNG render จาก PDF ที่ DPI คงที่ (200)",
  "source": "gov_public | partner | synthetic",
  "license": "CC-BY-4.0 | partner-consent | generated",
  "metadata": {
    "building_type": "บ้านพักอาศัย | อาคารพาณิชย์ | โรงงาน | ...",
    "discipline": "สถ. | วศ. | ไฟฟ้า | สุขาภิบาล",
    "sheet_type": "แปลนพื้น | รูปด้าน | รูปตัด | ผังบริเวณ",
    "scale": "1:100",
    "text_language": "th | en | mixed"
  },
  "counting_labels": {"Door": 10, "Window": 8, "Space": 12, "Bedroom": 3, "Toilet": 2},
  "qa_items": [{
    "qa_id": "ocr1",
    "qa_type": "ocr_qa | spatial_qa | counting_qa | comparative_qa",
    "question_th": "ห้องครัวมีพื้นที่เท่าไร?",
    "question_en": "What is the area of the kitchen?",
    "ground_truth": "15.5 ตร.ม.",
    "answer_aliases": ["15.5", "15.5 sq.m.", "15.5 m²"]
  }],
  "compliance_items": []
}
```

### 2.2 จุดออกแบบสำคัญ

1. **`counting_labels` ใช้ key ชุดเดียวกับ upstream** (Door/Window/Space/Bedroom/Toilet) → เทียบผลข้าม benchmark ได้ตรงๆ
2. **`answer_aliases`** — แก้ปัญหา judge ตัดสินคำตอบต่างภาษา/ต่างหน่วย ("39.37 ตารางเมตร" vs "39.37 m²")
3. **`compliance_items` จองไว้ตั้งแต่ Phase 1** — Phase 2 เติม `{rule_ref, question, expected_verdict}` โดยไม่แก้ schema
4. **`metadata.discipline`** — เผื่องานระบบตามหมวดแบบมาตรฐาน วสท. (upstream มีแต่สถาปัตย์)

### 2.3 ขนาดเป้าหมาย Phase 1

- **Object counting:** 120 แปลน (เท่า upstream) — แบบรัฐ ~60 / partner ~30 / synthetic ~30
- **QA:** ~200 คำถาม × 2 ภาษา กระจาย 4 ประเภท (OCR / spatial / counting / comparative) เท่าๆ กัน

### 2.4 Anonymization (บังคับสำหรับแบบ partner)

Checklist ก่อนเข้า dataset: ลบชื่อเจ้าของ, ที่อยู่โครงการ, ลายเซ็น + เลขใบประกอบวิชาชีพ, ชื่อบริษัทออกแบบ ออกจาก title block

---

## 3. สถาปัตยกรรมโค้ด

### 3.1 โครงสร้าง repo (`thai-aec-bench`)

```
thai-aec-bench/
├── dataset/
│   ├── images/TH-XXXX.png
│   ├── annotations/TH-XXXX.json    # ตาม schema ข้อ 2.1
│   └── manifest.csv                # index + license + source ทุกแปลน
├── src/
│   ├── vendored/                   # โค้ดจาก AECV-Bench (analyzers, parsers, benchmark)
│   ├── adapter.py                  # dataset เรา → format ที่ runner เดิมอ่าน
│   ├── judge_bilingual.py          # LLM judge รองรับไทย + answer_aliases
│   └── export_hf.py                # export ขึ้น Hugging Face
├── run_counting.py                 # wrapper เรียก vendored runner ผ่าน adapter
├── run_qa.py
├── run_judge.py
├── annotation_app/                 # ดัดแปลงจาก qa_evaluation_app (เพิ่มโหมดแก้คำตอบ)
└── results/
```

### 3.2 การตัดสินใจสำคัญ

1. **Vendor (copy) ไม่ใช่ submodule** — ต้องแก้ parser รองรับตัวเลข/หน่วยไทยอยู่แล้ว copy เข้า `src/vendored/` + ไฟล์ `VENDORED.md` ระบุ commit ต้นทาง
2. **Adapter ทำงานทางเดียว** — อ่าน `annotations/*.json` → สร้างโฟลเดอร์ `0000-XXXX/` ชั่วคราวตาม format upstream → runner เดิมทำงานได้ ผล CSV format เดิม → heatmap script เดิมใช้ได้ทันที
3. **Judge สองภาษา** — (ก) prompt ให้เทียบความหมายไม่ใช่ตัวอักษร + ส่ง `answer_aliases` (ข) เลือก judge model ใหม่ที่อ่านไทยแข็งแรง โดย validate กับ human labels จาก annotation app ก่อนใช้จริง
4. **QA รัน 2 ครั้งต่อข้อ** (TH / EN) → ได้ metric **Thai Language Gap**

---

## 4. Ground Truth Workflow

3 ขั้นตอน:

1. **AI pre-annotate:** โมเดล top-3 จาก AECV-Bench เดิม (Gemini 3.1 Pro, Qwen 3.5 Plus, GPT-5.4) annotate อิสระกัน — ตรงกันทั้ง 3 = draft "น่าจะถูก" (ตรวจเร็ว), ไม่ตรง = flag "ตรวจละเอียด"
2. **ทีมกรองรอบแรก** ผ่าน annotation app (โหมดแก้ไขคำตอบ ไม่ใช่แค่ mark ถูก/ผิด)
3. **ผู้เชี่ยวชาญ (ใบ กว./กส.) ตรวจรอบสุดท้าย** — ทุกข้อที่ flag + สุ่ม 15% ของข้อที่ผ่าน; ถ้า error rate > 5% ขยายการตรวจ

**กติกากัน bias:** โมเดลที่ใช้ pre-annotate ลง leaderboard ได้ แต่ต้องเปิดเผยใน methodology + ทุกข้อผ่านตามนุษย์อย่างน้อย 1 คู่เสมอ

---

## 5. Metrics, Leaderboard, การเผยแพร่

### 5.1 Metrics

| Metric | ที่มา |
|---|---|
| Accuracy (exact match), MAPE, per-category recall | เหมือน upstream → เทียบข้าม benchmark ได้ |
| **Thai Language Gap** = คะแนน EN − TH ต่อโมเดล | ใหม่ — จุดขายหลัก |
| **Cross-benchmark Delta** = คะแนนแปลนไทย − คะแนน AECV-Bench เดิม | ใหม่ — วัดว่าโมเดลอ่านแบบไทยด้อยกว่าแค่ไหน |

### 5.2 Leaderboard

Static HTML generate จาก results CSV (heatmap pipeline เดิม + หน้าตาราง) บน GitHub Pages — Phase 1 รับผลผ่าน PR (แนบ raw CSV + config) ยังไม่ทำระบบ submit อัตโนมัติ

### 5.3 การเผยแพร่

1. Dataset ขึ้น Hugging Face — license แยกต่อ record ตาม source (รัฐ/synthetic = CC-BY, partner = ตาม consent)
2. โค้ด + leaderboard บน GitHub
3. Technical report สองภาษา (methodology + ผลรัน ~15 โมเดลแรก)
4. ชวน วสท./มหาวิทยาลัย endorse หลังมีผลจริง

---

## 6. Phase 2 (โครงร่าง — ยังไม่ลงรายละเอียด)

เติม `compliance_items` ใน schema ที่จองไว้: คำถามเช็คแบบกับ**กฎกระทรวง ฉบับที่ 55** (ระยะถอยร่น, ทางหนีไฟ, ขนาดช่องเปิด) และมาตรฐาน วสท. ที่เกี่ยวข้อง รูปแบบ `{rule_ref, question_th/en, expected_verdict, reasoning}` — จะทำ design แยกอีกฉบับเมื่อ Phase 1 เสร็จ

---

## 7. ความเสี่ยงและการรับมือ

| ความเสี่ยง | การรับมือ |
|---|---|
| แบบ partner ติดลิขสิทธิ์/ข้อมูลส่วนบุคคล | Anonymization checklist บังคับ + consent เป็นลายลักษณ์อักษร + license ต่อ record |
| AI pre-annotate ทำให้ ground truth เอียงเข้าโมเดลที่ใช้ draft | ทุกข้อผ่านตามนุษย์ + เปิดเผย methodology + สุ่มตรวจ 15% |
| Judge model อ่านไทยไม่แม่น | Validate judge กับ human labels ก่อนใช้ (ได้ข้อมูลฟรีจาก annotation app) |
| ผู้เชี่ยวชาญไม่มีเวลา | AI draft ลดงานเหลือการ "ตรวจ" ไม่ใช่ "ทำใหม่" + จ่ายค่าตอบแทน freelance ได้ |

---

## 8. สิ่งที่ต้องทำถัดไป

1. User review design doc ฉบับนี้
2. เขียน implementation plan (ผ่าน writing-plans skill)
3. เริ่ม Phase 1: รวบรวมแบบรัฐชุดแรก → สร้าง schema + adapter → pilot 10-20 แปลนก่อนขยายเต็ม 120
