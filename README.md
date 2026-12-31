# Stock Screener (Fundamental + Technical)

แอปกรองหุ้นไทย (`.BK`) และหุ้นต่างประเทศแบบปรับค่า Config ได้เองทุกเงื่อนไข พัฒนาแยกจากไฟล์ Colab เดิม (`Stock.ipynb`) และแก้บั๊กสำคัญทั้งหมดเรียบร้อยแล้ว

## โครงสร้างไฟล์

```text
stock-screener/
├── app.py                        # หน้าเว็บแอป Streamlit (4 แท็บ: ภาพรวม/Combined, Fundamental, Technical, รายตัว)
├── screener.py                   # Logic กรอง, ให้คะแนน (Weights), จัดอันดับ, สลับ D/E และ Export Excel
├── metrics.py                    # ฟังก์ชันคำนวณ Fundamental & Technical (แก้บั๊กจาก Colab เดิมทั้งหมด)
├── fetch_data.py                 # สคริปต์ดึงข้อมูลแบบ Parallel (batch OHLCV + ThreadPoolExecutor)
├── requirements.txt              # รายการ library สำหรับรันและ deploy
├── data/
│   ├── tickers.csv               # รายชื่อหุ้น 933 ตัว (แก้เพิ่ม/ลบได้โดยไม่ต้องแตะโค้ด Python)
│   ├── stocks_latest.parquet     # ข้อมูลล่าสุด (สร้างหลังรัน fetch_data.py)
│   ├── stocks_latest.csv         # ข้อมูลล่าสุดแบบ CSV
│   └── meta.json                 # เวลาที่อัปเดตล่าสุด & รายชื่อหุ้นที่ดึงไม่สำเร็จ
└── .github/workflows/
    └── update_data.yml           # GitHub Actions อัปเดตข้อมูลอัตโนมัติ จันทร์–ศุกร์ 18:00 น. (ICT)
```

## สิ่งที่ปรับปรุงจาก Colab เดิม

1. **แก้บั๊ก `Payout Ratio`:** เก็บเป็นหน่วย `%` และเทียบกับ `%` ตรงกันทั้งตอนให้คะแนนและตอนกรอง (เดิมเทียบ `<= 0.80` ทำให้หลุดหมด)
2. **แก้ `TypeError` เมื่อ `payoutRatio` เป็น `None`:** ไม่ทำให้ข้อมูลหุ้นหายทั้งแถวอีกต่อไป และมี fallback คำนวณจากงบกระแสเงินสด
3. **สลับนิยาม `D/E Ratio` ได้ในแอป:** คำนวณเก็บทั้ง `Total Liabilities / Equity` (แบบ Cell 22) และ `Total Debt / Equity` (แบบ Cell 4/6)
4. **จับคู่ปันผลกับราคาเฉลี่ยตามปีปฏิทินจริง:** แก้ปัญหา `.iloc` เลื่อนปีเมื่อหุ้นเว้นจ่ายปันผล
5. **ไม่นับคะแนน `P/B` ซ้ำซ้อน:** เหลือเงื่อนไขเดียวที่ชัดเจน
6. **ปรับ `EPS CAGR 3Y` & `FCF 3Y` ให้ปลอดภัย:** `dropna()` ก่อนคำนวณ, เช็ค `eps_start > 0` และ `eps_end > 0`, align วันที่ระหว่าง OCF กับ CapEx
7. **Technical Indicator มาตรฐาน:** ใช้ Wilder's Smoothing RSI และ `adjust=False` สำหรับ EMA/MACD ให้ใกล้เคียง TradingView / Streaming
8. **แยก Data Pipeline ออกจากหน้าเว็บ:** ดึงข้อมูลครั้งเดียวเก็บเป็น Parquet/CSV ทำให้ปรับ filter บนหน้าเว็บได้ทันที (< 0.5 วินาที)

## วิธีรันบนเครื่อง (Local)

```bash
pip install -r requirements.txt

# 1. ทดสอบดึงตัวอย่าง 30 หุ้นก่อน (เร็ว)
python fetch_data.py --limit 30

# หรือดึงทั้งหมด 933 หุ้น
python fetch_data.py --workers 6 --sleep 0.15

# 2. เปิดเว็บแอป
streamlit run app.py
```

## วิธี Deploy ฟรี (GitHub + Streamlit Community Cloud)

1. สร้าง repository ใหม่บน GitHub แล้วอัปโหลดไฟล์ทั้งหมดในโฟลเดอร์ `stock-screener/` ขึ้นไป
2. เข้าแท็บ **Actions** ใน GitHub repo → เลือก `Update Stock Screener Data` → กด **Run workflow** เพื่อให้ GitHub ดึงข้อมูลหุ้นล่าสุดและ commit ลง `data/stocks_latest.*` (หลังจากนั้นจะรันให้อัตโนมัติทุกวัน จันทร์–ศุกร์ 18:00 น. ตามเวลาไทย)
3. ไปที่ [share.streamlit.io](https://share.streamlit.io) → เชื่อม GitHub → เลือก repo นี้ → ตั้ง Main file path เป็น `app.py` → กด **Deploy**
4. เปิดใช้งานแอปได้จากมือถือหรือคอมได้เลย!
