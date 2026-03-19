import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from sklearn.preprocessing import MinMaxScaler
import cv2
from PIL import Image
import pytesseract
import talib
import warnings

warnings.filterwarnings("ignore")

# تحديد مسار Tesseract OCR
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# إعداد التطبيق
st.title("تحليل وتوقع أسعار الأسهم")
st.sidebar.header("تحميل البيانات")

# تحميل ملف CSV عبر Streamlit
uploaded_file = st.sidebar.file_uploader("تحميل ملف البيانات", type=["csv"])

if uploaded_file is not None:
    data = pd.read_csv(uploaded_file)
    data['date'] = pd.to_datetime(data['date'])
    companies = data['Name'].unique()
    selected_company = st.sidebar.selectbox("اختر الشركة", companies)
    df = data[data['Name'] == selected_company]
    
    # عرض البيانات الأولية
    st.write("### عينة من البيانات:")
    st.write(df.sample(7))
    
    # حساب المؤشرات الفنية
    df['SMA_20'] = talib.SMA(df['close'], timeperiod=20)
    df['RSI'] = talib.RSI(df['close'], timeperiod=14)
    df['MACD'], df['MACD_signal'], _ = talib.MACD(df['close'])
    
    # عرض المؤشرات الفنية
    st.write("### المؤشرات الفنية:")
    st.write(df[['date', 'close', 'SMA_20', 'RSI', 'MACD', 'MACD_signal']].tail(10))
    
    # رسم المخططات
    st.write("### مخطط السعر اليومي:")
    fig, ax = plt.subplots()
    ax.plot(df['date'], df['close'], label="إغلاق")
    ax.plot(df['date'], df['open'], label="فتح")
    ax.legend()
    st.pyplot(fig)
    
    st.write("### حجم التداول:")
    fig, ax = plt.subplots()
    ax.plot(df['date'], df['volume'], label="الحجم", color='purple')
    ax.legend()
    st.pyplot(fig)
    
    # تجهيز البيانات للنموذج
    close_data = df.filter(['close'])
    dataset = close_data.values
    training_size = int(np.ceil(len(dataset) * .95))
    
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(dataset)
    
    train_data = scaled_data[0:training_size, :]
    x_train, y_train = [], []
    for i in range(60, len(train_data)):
        x_train.append(train_data[i-60:i, 0])
        y_train.append(train_data[i, 0])
    x_train, y_train = np.array(x_train), np.array(y_train)
    x_train = np.reshape(x_train, (x_train.shape[0], x_train.shape[1], 1))
    
    # إنشاء النموذج
    model = keras.models.Sequential([
        keras.layers.LSTM(64, return_sequences=True, input_shape=(x_train.shape[1], 1)),
        keras.layers.LSTM(64),
        keras.layers.Dense(32),
        keras.layers.Dropout(0.5),
        keras.layers.Dense(1)
    ])
    model.compile(optimizer='adam', loss='mean_squared_error')
    
    if st.sidebar.button("تدريب النموذج"):
        model.fit(x_train, y_train, epochs=10, verbose=1)
        st.sidebar.success("تم تدريب النموذج بنجاح!")
    
    # التنبؤ بالأسعار المستقبلية
    test_data = scaled_data[training_size - 60:, :]
    x_test = []
    for i in range(60, len(test_data)):
        x_test.append(test_data[i-60:i, 0])
    x_test = np.array(x_test)
    x_test = np.reshape(x_test, (x_test.shape[0], x_test.shape[1], 1))
    
    predictions = model.predict(x_test)
    predictions = scaler.inverse_transform(predictions)
    
    # إضافة التنبؤات إلى البيانات
    train = df[:training_size]
    test = df[training_size:].copy()
    test['Predictions'] = predictions
    
    # رسم مقارنة بين الأسعار الفعلية والمتوقعة
    st.write("### المقارنة بين الأسعار الفعلية والتنبؤات:")
    fig, ax = plt.subplots(figsize=(10,5))
    ax.plot(train['date'], train['close'], label='الأسعار الفعلية (التدريب)', color='blue')
    ax.plot(test['date'], test['close'], label='الأسعار الفعلية (الاختبار)', color='green')
    ax.plot(test['date'], test['Predictions'], label='التوقعات', color='red', linestyle='dashed')
    ax.legend()
    st.pyplot(fig)
    
    # تحليل صورة المخطط
    st.sidebar.header("رفع صورة لاختبار النموذج")
    uploaded_image = st.sidebar.file_uploader("تحميل صورة للمخطط", type=["png", "jpg", "jpeg"])
    
    if uploaded_image:
        image = Image.open(uploaded_image)
        st.image(image, caption="الصورة التي تم تحميلها", use_container_width=True)
        
        # تحويل الصورة إلى RGB ثم إلى OpenCV
        image = cv2.cvtColor(np.array(image.convert("RGB")), cv2.COLOR_RGB2BGR)
        
        # تحويل الصورة إلى تدرجات الرمادي
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # استخراج الحواف
        edges = cv2.Canny(gray, 50, 150)
        st.image(edges, caption="الصورة المعالجة", use_container_width=True)

        # استخراج الأرقام باستخدام OCR
        extracted_text = pytesseract.image_to_string(gray)
        st.sidebar.write("### النص المستخرج من الصورة:")
        st.sidebar.write(extracted_text)

        # تحليل البيانات المستخرجة
        extracted_numbers = [float(s) for s in extracted_text.split() if s.replace('.', '', 1).isdigit()]
        if extracted_numbers:
            avg_extracted = np.mean(extracted_numbers)
            st.sidebar.write(f"المتوسط الحسابي للأرقام المستخرجة: {avg_extracted}")
            
            # مقارنة البيانات بالصورة
            latest_close = df['close'].iloc[-1]
            if avg_extracted > latest_close * 1.02:
                st.sidebar.success("🔼 التوصية: شراء")
            elif avg_extracted < latest_close * 0.98:
                st.sidebar.error("🔻 التوصية: بيع")
            else:
                st.sidebar.info("🔹 التوصية: استمرار")
        else:
            st.sidebar.warning("لم يتم العثور على أرقام قابلة للتحليل.")


#streamlit run "c:/Users/ASUS/Desktop/import streamlit as st.py"
