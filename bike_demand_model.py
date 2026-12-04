import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# 1. 데이터 로드
df = pd.read_csv('SeoulBikeData.csv', encoding='cp949')

# 2. 컬럼명 정리
df.columns = [
    'Date', 'Rented_Bike_Count', 'Hour', 'Temperature', 'Humidity',
    'Wind_speed', 'Visibility', 'Dew_point_temp', 'Solar_Radiation',
    'Rainfall', 'Snowfall', 'Seasons', 'Holiday', 'Functioning_Day'
]

# 3. 데이터 전처리
# 비운영일 제외
df = df[df['Functioning_Day'] == 'Yes'].copy()

# 계절(Seasons) 매핑 (Spring: 0, Summer: 1, Autumn: 2, Winter: 3)
season_map = {'Spring': 0, 'Summer': 1, 'Autumn': 2, 'Winter': 3}
df['Season_Code'] = df['Seasons'].map(season_map)

# 주말 및 공휴일 변수 생성
df['Date'] = pd.to_datetime(df['Date'], format='%d/%m/%Y')
df['Is_Weekend'] = df['Date'].dt.dayofweek.apply(lambda x: 1 if x >= 5 else 0)
df['Is_Holiday'] = df['Holiday'].apply(lambda x: 1 if x == 'Holiday' else 0)

# 핵심 특성(Feature) 선택 (계절 코드 포함)
features = ['Season_Code', 'Hour', 'Temperature', 'Humidity', 'Wind_speed', 'Rainfall', 'Is_Weekend', 'Is_Holiday']
target = 'Rented_Bike_Count'

X = df[features]
y = df[target]

# 학습/테스트 데이터 분할 (8:2)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. 회귀 알고리즘 비교
models = {
    'Linear Regression': LinearRegression(),
    'Gradient Boosting': GradientBoostingRegressor(n_estimators=200, learning_rate=0.1, max_depth=5, random_state=42),
    'Random Forest': RandomForestRegressor(n_estimators=200, max_depth=15, random_state=42)
}

best_model = None
best_r2 = -1
best_name = ""

print("=== 모델별 성능 비교 결과 ===")
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    print(f"[{name}] R2 Score(정확도): {r2:.4f} ({r2*100:.1f}%) | MAE: {mae:.1f}대 | RMSE: {rmse:.1f}대")
    
    if r2 > best_r2:
        best_r2 = r2
        best_model = model
        best_name = name

# 5. 최고 성능 모델 저장
model_data = {
    'model': best_model,
    'features': features,
    'r2_score': best_r2,
    'model_name': best_name
}
joblib.dump(model_data, 'bike_model.joblib')
print(f"\n최종 선정 모델: {best_name} (정확도 {best_r2*100:.1f}%) -> 'bike_model.joblib' 저장 완료!")