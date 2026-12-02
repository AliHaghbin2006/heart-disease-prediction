# پیش‌بینی بیماری با الگوریتم‌های دسته‌بندی

در این پروژه با استفاده از اطلاعات ۱۰۰۰ بیمار (سن، قند خون، کلسترول، فشار خون، BMI و ...) پیش‌بینی می‌کنیم که فرد بیماری دارد یا نه.
چهار الگوریتم با هم مقایسه شده‌اند:

- KNN
- SVM
- Decision Tree
- Logistic Regression

## نتایج (روی داده‌ی test)

| مدل | Accuracy | Precision | Recall | F1 | AUC |
|---|---|---|---|---|---|
| KNN | 0.835 | 0.860 | 0.800 | 0.829 | 0.919 |
| SVM | 0.850 | 0.818 | 0.900 | 0.857 | 0.955 |
| Decision Tree | 0.905 | 0.886 | 0.930 | 0.907 | 0.930 |
| Logistic Regression | 0.825 | 0.804 | 0.860 | 0.831 | 0.915 |

نمودارها در پوشه‌ی `results/` ذخیره می‌شوند.

## ساختار پروژه

```
heart-disease-prediction/
├── data/disease_prediction.csv      # دیتاست
├── notebooks/heart_disease_project.ipynb   # نوت‌بوک اصلی (نسخه‌ی اولیه)
├── src/
│   ├── config.py        # تنظیمات و نام ستون‌ها
│   ├── data_loader.py   # خواندن داده و پیش‌پردازش
│   ├── eda.py           # نمودارهای تحلیل داده
│   ├── data_prep.py     # train/test و استانداردسازی
│   ├── evaluation.py    # معیارهای ارزیابی
│   ├── models.py        # KNN, SVM, Decision Tree, Logistic Regression
│   └── analysis.py      # مقایسه‌ی مدل‌ها، ROC، تحلیل خطا
├── results/             # نمودارها و جدول نتایج
├── main.py              # اجرای کل پروژه
└── requirements.txt
```

## نحوه‌ی اجرا

```bash
pip install -r requirements.txt
python main.py
```

## دیتاست

۱۰۰۰ ردیف و ۱۴ ستون؛ بدون مقدار گمشده و بدون ردیف تکراری. ستون هدف: `disease` (Yes/No).
