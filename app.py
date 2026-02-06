import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

st.set_page_config(layout="wide", page_title="Universal CSV Analyzer")

@st.cache_data
def load_data(file):
    return pd.read_csv(file)

col1, col2 = st.columns([2, 1])

with col1:
    st.title("Universal CSV Analyzer")
    file = st.file_uploader("Выберите CSV-файл", type=["csv"])

if file is not None:
    df = load_data(file)
    
    with col1:
        st.write(df.head())

        st.subheader("Анализ данных")
        st.write(f"Размерность данных: {df.shape[0]} строк, {df.shape[1]} столбцов")
        st.write(f"Количество пропущенных значений: {df.isnull().sum().sum()}")
        st.write(f"Типы данных: {df.dtypes}")

        st.subheader("Статистика")
        st.write(df.describe())

        st.subheader("Корреляция")
        corr_matrix = df.corr(numeric_only=True) 
        st.write(corr_matrix)

        st.subheader("Визуализация")
        numeric_df = df.select_dtypes(include=['float64', 'int64'])
        if not numeric_df.empty:
            st.bar_chart(numeric_df.iloc[:50]) 
        else:
            st.write("Нет числовых данных для графика")

    with col2:
        st.subheader("Параметры обучения")
        target_column = st.selectbox("Целевой столбец", df.columns)
        test_size = st.slider("Размер тестовой выборки", 0.1, 0.9, 0.2)

        if st.button("Обучить модель"):
            try:
                X = df.drop(target_column, axis=1)
                y = df[target_column]
                
                X = X.select_dtypes(include=[np.number])
                
                if X.empty:
                    st.error("Ошибка: Нет числовых признаков для обучения модели!")
                else:
                    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)

                    le = LabelEncoder()
                    y_train = le.fit_transform(y_train)
                    y_test = le.transform(y_test)

                    model = RandomForestClassifier(n_estimators=100, random_state=42)
                    model.fit(X_train, y_train)

                    y_pred = model.predict(X_test)
                    accuracy = accuracy_score(y_test, y_pred)
                    report = classification_report(y_test, y_pred, output_dict=True) 
                    matrix = confusion_matrix(y_test, y_pred)

                    st.success(f"Точность: {accuracy:.3f}")
                    st.write("Отчет о классификации:")
                    st.dataframe(pd.DataFrame(report).transpose()) 
                    st.write("Матрица ошибок:")
                    st.write(matrix)
            except Exception as e:
                st.error(f"Ошибка при обучении: {e}")

else:
    with col1:
        st.info("Пожалуйста, загрузите CSV файл для начала работы.")
