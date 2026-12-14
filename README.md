# سامانه تشخیص پلاک خودرو ایرانی

اپلیکیشن تحت وب برای تشخیص و خواندن پلاک ملی ایران با **Streamlit** و مدل **ONNX CRNN** تخصصی.

## امکانات

- رابط فارسی RTL با تم مشکی–طلایی
- انتخاب دستی محدوده پلاک روی تصویر (کادر تعاملی)
- مدل CRNN آموزش‌دیده روی پلاک ایرانی (نه OCR عمومی)
- پیش‌پردازش استاندارد (CLAHE، bilateral، unsharp)
- دیکد CTC و قالب‌بندی خروجی استاندارد: `۱۲ ب ۳۴۵ | ۶۷`
- امکان اصلاح دستی نتیجه

## اجرا

```bash
python -m venv .venv

# ویندوز
.venv\Scripts\activate

# مک / لینوکس
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

مدل در اولین اجرا از Hugging Face دانلود می‌شود و در پوشه `models/` ذخیره می‌گردد.

## ساختار

```
iran_plate_ocr/
├── app.py
├── requirements.txt
├── README.md
└── models/          # مدل در اولین اجرا دانلود می‌شود
```

## مدل

- منبع: [Dibachain/Platrix](https://huggingface.co/Dibachain/Platrix)
- فایل: `ocr_crnn.onnx`
- ورودی: تصویر خاکستری ۱۲۸×۳۲

## وابستگی‌ها

- streamlit
- onnxruntime
- opencv-python-headless
- streamlit-cropper
- Pillow, numpy, requests

## نکته

این پروژه جنبه آموزشی دارد. دقت به کیفیت تصویر، زاویه و انتخاب درست محدوده پلاک وابسته است.
