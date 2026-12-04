import joblib
import pandas as pd

SEASON_NAMES = {0: '봄(Spring)', 1: '여름(Summer)', 2: '가을(Autumn)', 3: '겨울(Winter)'}
# 계절별 서울 평균 대표 기상값 (기온, 습도, 풍속, 강수량)
SEASON_DEFAULTS = {
    0: (15.0, 55.0, 2.0, 0.0),  # 봄
    1: (27.0, 70.0, 1.8, 0.0),  # 여름
    2: (16.0, 60.0, 1.5, 0.0),  # 가을
    3: (-1.0, 50.0, 2.2, 0.0)   # 겨울
}

def load_trained_model():
    try:
        data = joblib.load('bike_model.joblib')
        return data['model'], data['features'], data['model_name'], data['r2_score']
    except FileNotFoundError:
        print("오류: 'bike_model.joblib' 파일이 없습니다. 먼저 bike_demand_model.py를 실행하세요.")
        exit()

def select_season():
    print("계절을 선택하세요 -> 0: 봄, 1: 여름, 2: 가을, 3: 겨울")
    while True:
        s = int(input("계절 번호 입력 (0~3): "))
        if s in SEASON_NAMES:
            return s
        print("0~3 사이의 숫자를 입력하세요.")

# [기능 A] 계절에 따른 수요 예측
def feature_A_season_demand(model, features):
    print("\n==========================================")
    print("   [기능 A] 계절에 따른 따릉이 수요 예측")
    print("==========================================")
    season = select_season()
    hour = int(input("예측할 시간(0~23시)을 입력하세요 (예: 14): "))
    is_weekend = int(input("주말 여부 (평일: 0, 주말: 1): "))
    
    use_default = input("해당 계절의 평균 날씨를 자동 적용할까요? (y/n): ").strip().lower()
    if use_default == 'y':
        temp, humidity, wind, rainfall = SEASON_DEFAULTS[season]
        print(f"-> {SEASON_NAMES[season]} 평균 기상 적용 (기온 {temp}°C, 습도 {humidity}%, 풍속 {wind}m/s)")
    else:
        temp = float(input("기온(°C) 입력: "))
        humidity = float(input("습도(%) 입력: "))
        wind = float(input("풍속(m/s) 입력: "))
        rainfall = float(input("강수량(mm) 입력 (없으면 0): "))

    input_df = pd.DataFrame([[season, hour, temp, humidity, wind, rainfall, is_weekend, 0]], columns=features)
    pred = max(0, int(round(model.predict(input_df)[0])))
    print(f"\n>> 예측 결과: [{SEASON_NAMES[season]} / {hour}시] 예상 대여량은 약 [{pred:,}대] 입니다.")

    # 4계절 전체 비교 요약도 함께 제공
    print("\n--- 동일 시간대 4계절 평균 날씨 기준 수요 비교 ---")
    for s_code, s_name in SEASON_NAMES.items():
        t, h, w, r = SEASON_DEFAULTS[s_code]
        df_s = pd.DataFrame([[s_code, hour, t, h, w, r, is_weekend, 0]], columns=features)
        p_s = max(0, int(round(model.predict(df_s)[0])))
        print(f"  - {s_name:12s} ({t:4.1f}°C): 약 {p_s:,}대")
# [기능 B] 시간대별 수요 비교 (아침, 점심, 저녁 예상 대여량 + 피크타임 분석)
def feature_B_time_comparison(model, features):
    print("\n============================================================")
    print("   [기능 B] 시간대별 수요 비교 (아침/점심/저녁 & 피크타임 분석)")
    print("============================================================")
    season = select_season()
    temp = float(input("낮 기준 기온(°C)을 입력하세요 (예: 20): "))
    humidity = float(input("습도(%)를 입력하세요 (예: 55): "))
    rainfall = float(input("강수량(mm)을 입력하세요 (없으면 0): "))
    is_weekend = int(input("주말 여부 (평일: 0, 주말: 1): "))

    # 주요 시간대 정의 (아침 출근: 8시, 점심: 12시, 저녁 퇴근: 18시)
    key_times = {'아침(08시)': 8, '점심(12시)': 12, '저녁(18시)': 18}
    print("\n--- 주요 시간대별 예상 대여량 ---")
    for label, h in key_times.items():
        # 시간대별 일교차 반영
        adj_temp = temp - 4.0 if h == 8 else (temp if h == 12 else temp - 2.0)
        df_t = pd.DataFrame([[season, h, adj_temp, humidity, 1.8, rainfall, is_weekend, 0]], columns=features)
        pred_t = max(0, int(round(model.predict(df_t)[0])))
        print(f"  ▶ {label} (기온 {adj_temp:.1f}°C): 약 {pred_t:,}대")

    # 0시~23시 전체 스캔을 통한 피크타임 분석
    hourly_results = []
    for h in range(24):
        adj_temp = temp + (h - 14) * 0.3 if h <= 14 else temp - (h - 14) * 0.4
        df_h = pd.DataFrame([[season, h, adj_temp, humidity, 1.8, rainfall, is_weekend, 0]], columns=features)
        pred_h = max(0, int(round(model.predict(df_h)[0])))
        hourly_results.append((h, pred_h))

    peak_hour, peak_val = max(hourly_results, key=lambda x: x[1])
    low_hour, low_val = min(hourly_results, key=lambda x: x[1])

    print("\n--- 하루 전체(0~23시) 피크타임 분석 결과 ---")
    print(f"  🔥 최고 피크타임: {peak_hour}시 (약 {peak_val:,}대 예상)")
    print(f"  💤 최저 수요시간: {low_hour}시 (약 {low_val:,}대 예상)")
# [기능 C] 날씨별 수요 비교 (기온/날씨 변경 시 대여량 변화 예측)
def feature_C_weather_comparison(model, features):
    print("\n============================================================")
    print("   [기능 C] 날씨별 수요 비교 (기온 및 기상 변화에 따른 수요 변화)")
    print("============================================================")
    season = select_season()
    hour = int(input("비교할 기준 시간(0~23시)을 입력하세요 (예: 15): "))
    is_weekend = int(input("주말 여부 (평일: 0, 주말: 1): "))

    print("\n[조건 1: 기준 날씨 입력]")
    temp1 = float(input("기준 기온(°C): "))
    hum1 = float(input("기준 습도(%): "))
    rain1 = float(input("기준 강수량(mm): "))

    print("\n[조건 2: 변경할 날씨 입력]")
    temp2 = float(input("변경 기온(°C): "))
    hum2 = float(input("변경 습도(%): "))
    rain2 = float(input("변경 강수량(mm): "))

    df1 = pd.DataFrame([[season, hour, temp1, hum1, 1.8, rain1, is_weekend, 0]], columns=features)
    df2 = pd.DataFrame([[season, hour, temp2, hum2, 1.8, rain2, is_weekend, 0]], columns=features)

    pred1 = max(0, int(round(model.predict(df1)[0])))
    pred2 = max(0, int(round(model.predict(df2)[0])))
    diff = pred2 - pred1
    pct = (diff / pred1 * 100) if pred1 > 0 else 0.0

    print("\n--- 날씨 변화에 따른 대여량 비교 결과 ---")
    print(f"  • 기존 날씨 ({temp1}°C, 습도 {hum1}%, 강수 {rain1}mm): 약 {pred1:,}대")
    print(f"  • 변경 날씨 ({temp2}°C, 습도 {hum2}%, 강수 {rain2}mm): 약 {pred2:,}대")
    
    if diff > 0:
        print(f"  >> 변화 분석: 날씨가 바뀌면 대여량이 약 [{diff:,}대 증가 (+{pct:.1f}%)] 합니다.")
    elif diff < 0:
        print(f"  >> 변화 분석: 날씨가 바뀌면 대여량이 약 [{abs(diff):,}대 감소 ({pct:.1f}%)] 합니다.")
    else:
        print("  >> 변화 분석: 대여량에 큰 변화가 없습니다.")

def main():
    model, features, model_name, r2 = load_trained_model()
    print("============================================================")
    print("   🚲 날씨와 시간에 따른 서울시 따릉이 대여 수요 예측 서비스")
    print(f"   (적용 모델: {model_name} / 검증 정확도 R²: {r2*100:.1f}%)")
    print("============================================================")
    
    while True:
        print("\n[메뉴 선택]")
        print("1. [기능 A] 계절에 따른 수요 예측")
        print("2. [기능 B] 시간대별 수요 비교 (아침/점심/저녁 & 피크타임 분석)")
        print("3. [기능 C] 날씨별 수요 비교 (기온/날씨 변화에 따른 대여량 변화)")
        print("0. 프로그램 종료")
        
        choice = input("원하는 기능 번호를 입력하세요: ").strip()
        if choice == '1':
            feature_A_season_demand(model, features)
        elif choice == '2':
            feature_B_time_comparison(model, features)
        elif choice == '3':
            feature_C_weather_comparison(model, features)
        elif choice == '0':
            print("프로그램을 종료합니다.")
            break
        else:
            print("잘못된 입력입니다. 0~3 사이의 숫자를 입력하세요.")

if __name__ == "__main__":
    main()
