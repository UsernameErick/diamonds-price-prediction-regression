import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split
from catboost import CatBoostRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import shap
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

df = sns.load_dataset("diamonds") # в этот раз датасет идёт вместе с библиотекой

print(df.info())
print(df.isna().sum())
print(df.head(10))
print(df.describe())

plt.hist(df["price"], bins = 50)
plt.xlabel("Price")
plt.ylabel("Count")
#plt.show()

corr = df.corr(numeric_only=True)
corr["price"].sort_values(ascending=False)
print(corr.head(15))

# небольшой вывод: цена бриллианта сильнее всего связана с его весом(carat), параметры x, y, z тоже имеют положительную корреляцию, но лишь как следствие его веса(тяжелее -> объемнее(чаще))
# depth и table имеют очень слабую линейную связь с ценой -> цена определяется не только размерами
# дешевых бриллиантов очень много, а дорогих - мало

# приступим к проверке гипотез - взаимосвязей цены с разными параметрами:
df.boxplot(column = "price", by = "cut")
plt.title("Price by Cut") # cut - огранка
plt.suptitle("")
plt.xlabel("Cut")
plt.ylabel("Price")
#plt.show()

df.boxplot(column = "price", by = "color")
plt.title("Price by Color")
plt.suptitle("")
plt.xlabel("Color")
plt.ylabel("Price")
#plt.show()

df.boxplot(column = "price", by = "clarity")
plt.title("Price by Clarity") # clarity - чистота, отсутствие трещин и т.п.
plt.suptitle("")
plt.xlabel("Clarity")
plt.ylabel("Price")
#plt.show()
# небольшой вывод: по серединному значению fair cut, J color, si2 clarity самые часто продающиеся. существует другой параметр, определяющий покупку

# проверим гипотезу, что дело в размере бриллианта
print(df.groupby("cut", observed=True)[["carat", "price"]].mean())
print(df.groupby("color", observed=True)[["carat", "price"]].mean())
print(df.groupby("clarity", observed=True)[["carat", "price"]].mean())

# узнаем результаты сочетания признаков
print("Feature Interactions\n", df.groupby(["cut", "clarity"], observed=True)[["carat", "price"]].mean().round(2))
df["price_per_carat"] = df["price"] / df["carat"]
print("price per carat\n", df.groupby(["cut", "clarity"], observed=True)[["price_per_carat"]].mean().round(2))

# heatmap средняя цена для каждой комбинации огранки и чистоты
pivot = df.pivot_table(values="price", index="cut", columns="clarity", aggfunc="mean", observed=True)
plt.figure(figsize=(10, 6))
sns.heatmap(pivot, annot=True, fmt=".0f", cmap="YlOrRd")
plt.title("Average Price by Cut and Clarity")
#plt.show()

# посмотреть кол-во
print("Number of gems\n", pd.crosstab(df["cut"], df["clarity"]))

# построим модель регрессии для предсказания цены бриллианта по его параметрам
# сравним результат моделей (CatBoost, RF, XGBoost), сделаем Feature Importance, узнаем причины цен с SHAP
X = df.drop(columns=["price", "price_per_carat"])
y = df["price"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
cat_features = ["cut", "color", "clarity"]

# CatBoost
def run_catboost():
    model = CatBoostRegressor(random_state=42, verbose=0)
    model.fit(X_train, y_train, cat_features=cat_features)
    pred = model.predict(X_test)

    print("\n>>>>>>>>>> CatBoost")
    print(f"MAE: {mean_absolute_error(y_test, pred)}") # на сколько долларов в среднем ошибается модель? в нашем случае на 269 баксов
    print(f"RMSE: {mean_squared_error(y_test, pred)**0.5}") # rmse всегда больше mae, потому что ошибки возводятся в квадрат. показывает большие промахи
    print(f"R2: {r2_score(y_test, pred)}") # R2 = 0 - модель ничем не лучше простого среднего ариф., R2 = 0.5 - объяснила половину зависимости цен, R2 = 1 - смогла объяснить всё

    return model, pred

# RandomForest
def run_randomforest():
    # т.к. RF не умеет работать с категориальными признаками, сначала сделаем get_dummies
    df_rf = df.copy()
    df_rf = pd.get_dummies(df_rf, drop_first=True)
    # и используем dummies-признаки с новыми X_rf, y_rf
    X_rf = df_rf.drop(columns=["price", "price_per_carat"])
    y_rf = df_rf["price"]
    X_train_rf, X_test_rf, y_train_rf, y_test_rf = train_test_split(X_rf, y_rf, random_state=42, test_size=0.2)

    model = RandomForestRegressor(random_state=42)
    model.fit(X_train_rf, y_train_rf)
    pred = model.predict(X_test_rf)

    print("\n>>>>>>>>>> RandomForestRegressor")
    print(f"MAE: {mean_absolute_error(y_test, pred)}") 
    print(f"RMSE: {mean_squared_error(y_test, pred)**0.5}") 
    print(f"R2: {r2_score(y_test, pred)}")

    return model, pred

# XGBoost
def run_xgboost():
    model = XGBRegressor(random_state = 42)
    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    print("\n>>>>>>>>>> XGBRegressor")
    print(f"MAE: {mean_absolute_error(y_test, pred)}") 
    print(f"RMSE: {mean_squared_error(y_test, pred)**0.5}") 
    print(f"R2: {r2_score(y_test, pred)}")

    return model, pred

# feature importances CatBoost
def catboost_feature_importances(model):
    feature_importance = pd.DataFrame({"Feature": model.feature_names_, "Importance": model.feature_importances_})
    feature_importance = feature_importance.sort_values("Importance", ascending=False)
    print(feature_importance.head(10))

# shap
def explain_model(model, X_test):
    explainer = shap.TreeExplainer(model)
    shap_values = explainer(X_test)

    plt.close("all")
    shap.plots.beeswarm(shap_values) # нарисовать график
    return shap_values # забрать значения shap, чтобы использовать дальше (если надо)

# сравним реальную цену и предсказание случайного бриллианта (локальный уровень shap)
def random_item_check(model):
    i = np.random.randint(len(X_test)) 
    print("Random brilliant check:\nReal price:", y_test.iloc[i])
    print("Predicted price:", model.predict(X_test.iloc[[i]])[0]) # просто предсказываем только 1 бриллиант
    shap.plots.waterfall(shap_values_cat[i]) # отдельно строим график SHAP для этого бриллианта

# выводим наши модели:
model_cat, pred_cat = run_catboost()
model_rf, pred_rf = run_randomforest()
model_xgb, pred_xgb = run_xgboost()
catboost_feature_importances(model_cat)

shap_values_cat = explain_model(model_cat, X_test) # выведем SHAP для CatBoost модели. E[f(x)] - базовое значение до предсказания(просто среднее), f(x) - итоговое значение предсказания

random_item_check(model_cat) # можно вписать модель у которой мы не меняли X (в RF меняли для get_dummies)

# сохранение модели для дальнейшего использования
# model_cat.save_model("models/catboost_model_diamonds.cbm")
# print(model_cat.feature_names_)