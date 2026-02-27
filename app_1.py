# Import các thư viện cần thiết
import os
import yfinance as yf
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import MinMaxScaler, StandardScaler
import streamlit as st
import io

# =============================================================================
# CẤU HÌNH TRANG STREAMLIT
# =============================================================================
st.set_page_config(layout="wide", page_title="Phân tích Bất thường Cổ phiếu")

# =============================================================================
# CÁC HÀM XỬ LÝ (Đã bọc trong cache của Streamlit)
# =============================================================================

# --- 1. HÀM TẢI VÀ LÀM SẠCH DỮ LIỆU ---
@st.cache_data
def load_and_clean_data(uploaded_file):
    """
    Tải dữ liệu từ file upload, làm sạch và trả về df_clean và issue_log.
    """
    if uploaded_file is None:
        return None, None

    try:
        # Đọc file upload
        df = pd.read_csv(uploaded_file)
    except Exception as e:
        st.error(f"Lỗi khi đọc file: {e}")
        return None, None

    df_raw = df.copy()

    # Clean data
    df.isnull().sum()
    coin_lables = df.columns
    for lable in coin_lables:
        if lable != 'Date':
            df[lable] = pd.to_numeric(df[lable], errors="coerce")

    df.dropna(inplace=True)
    df['Date'] = pd.to_datetime(df['Date'])
    df.drop_duplicates(inplace=True)

    # Kiểm tra logic OHLC
    mask_invalid = (df['High'] < df[['Open', 'Close', 'Low']].max(axis=1)) | (df['Low'] > df[['Open', 'Close', 'Low']].min(axis=1))
    data_issue_log = df.loc[mask_invalid, ['Date', 'Open', 'High', 'Low', 'Close']]

    # Kiểm tra giá và khối lượng = 0
    mask_zero = (df['Volume'] == 0) | (df[['Open', 'High', 'Low', 'Close']] == 0).any(axis=1)
    data_issue_log = pd.concat([data_issue_log, df.loc[mask_zero, ['Date', 'Open', 'High', 'Low', 'Close', 'Volume']]])
    
    # Kiểm tra ngày thiếu
    df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
    df = df.sort_values('Date').reset_index(drop=True)
    df['gap_days'] = df['Date'].diff().dt.days
    missing_days = df[df['gap_days'] > 3][['Date', 'gap_days']]
    
    data_issue_log = data_issue_log.drop_duplicates().sort_values('Date')
    
    df_clean = df.copy()
    return df_clean, data_issue_log, df_raw, missing_days

# --- 2. HÀM TẠO ĐẶC TRƯNG (FEATURE ENGINEERING) ---
@st.cache_data
def create_features(df_clean):
    """
    Tạo tất cả các đặc trưng kỹ thuật từ df_clean.
    """
    df = df_clean.copy().sort_values('Date').reset_index(drop=True)
    
    CLOSE, OPEN, HIGH, LOW, VOL = 'Close', 'Open', 'High', 'Low', 'Volume'

    df['intraday_range'] = df[HIGH] - df[LOW]
    df['return'] = df['Close'].pct_change()
    df['volatility_120'] = df['return'].rolling(120, min_periods=120).std()
    
    df['log_return'] = np.log(df[CLOSE] / df[CLOSE].shift(1))
    df['range_pct'] = (df['High'] - df['Low']) / df['Close']
    df['close_open_ret'] = (df['Close'] - df['Open']) / df['Open']

    win = 120
    df['vol_mean'] = df['Volume'].rolling(win).mean()
    df['vol_std'] = df['Volume'].rolling(win).std()
    df['ret_mean'] = df['return'].rolling(win).mean()
    df['ret_std'] = df['return'].rolling(win).std()

    df['vol_z'] = (df['Volume'] - df['vol_mean']) / df['vol_std']
    df['ret_z'] = (df['return'] - df['ret_mean']) / df['ret_std']

    df['vol_ratio'] = df['Volume'] / df['Volume'].rolling(30).mean()

    df['MA_5'] = df['Close'].rolling(5).mean()
    df['MA_20'] = df['Close'].rolling(20).mean()
    df['MA_50'] = df['Close'].rolling(50).mean()

    delta = df['Close'].diff()
    gain = delta.where(delta > 0, 0).rolling(14, min_periods=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14, min_periods=14).mean()
    rs = gain / loss
    df['RSI_14'] = 100 - (100 / (1 + rs))

    ma20 = df['Close'].rolling(20).mean()
    std20 = df['Close'].rolling(20).std()
    df['BB_upper'] = ma20 + 2 * std20
    df['BB_lower'] = ma20 - 2 * std20
    df['BB_pos'] = (df['Close'] - ma20) / (2 * std20)

    ema12 = df['Close'].ewm(span=12, adjust=False).mean()
    ema26 = df['Close'].ewm(span=26, adjust=False).mean()
    df['MACD_line'] = ema12 - ema26
    df['MACD_signal'] = df['MACD_line'].ewm(span=9, adjust=False).mean()
    df['MACD_hist'] = df['MACD_line'] - df['MACD_signal']

    tr = pd.concat([
        df['High'] - df['Low'],
        (df['High'] - df['Close'].shift(1)).abs(),
        (df['Low'] - df['Close'].shift(1)).abs()
    ], axis=1).max(axis=1)
    df['ATR_14'] = tr.rolling(14).mean()

    for col in ['return', 'vol_ratio', 'range_pct', 'RSI_14']:
        df[col + '_z'] = (df[col] - df[col].rolling(30, min_periods=20).mean()) / df[col].rolling(30, min_periods=20).std()

    df_feat = df.dropna().reset_index(drop=True)
    return df_feat

# --- 3. HÀM PHÁT HIỆN BẤT THƯỜNG (RULE-BASED) ---
@st.cache_data
def run_rule_based(df_feat):
    """
    Chạy mô hình dựa trên luật (rule-based).
    """
    df = df_feat.copy()
    
    ma30_vol = df['Volume'].rolling(30, min_periods=30).mean()

    df['flag_vol_return'] = (df['vol_ratio'] > 1.8) & (df['return'].abs() > 0.02)
    df['flag_bollinger'] = (df['Close'] > df['BB_upper'] * 1.002) & (df['Volume'] > 1.2 * ma30_vol)

    abs_ret_z = df['ret_z'].abs()
    vol_z = df['vol_z']

    cond_high = ((abs_ret_z >= 2.0) | (vol_z >= 2.0))
    cond_med = ((abs_ret_z.between(1.2, 2.0, inclusive='left')) |
              (vol_z.between(1.2, 2.0, inclusive='left')) |
              (df['intraday_range'] >= 0.015))
    cond_low = ((abs_ret_z.between(0.8, 1.2, inclusive='left')) |
              (vol_z.between(0.8, 1.2, inclusive='left')))

    df['z_band'] = 'None'
    df.loc[cond_low, 'z_band'] = 'Low'
    df.loc[cond_med, 'z_band'] = 'Medium'
    df.loc[cond_high, 'z_band'] = 'High'

    z_star = np.maximum(abs_ret_z, vol_z)
    df['z_intensity'] = np.clip((z_star - 0.8) / (2.0 - 0.8), 0, 1)

    df['flag_rsi_pump'] = (df['RSI_14'] > 70) & (df['vol_ratio'] > 1.5)
    df['binary_flags'] = (
        df['flag_vol_return'].astype(int) +
        df['flag_bollinger'].astype(int) +
        df['flag_rsi_pump'].astype(int)
    ) / 3.0

    df['rule_score'] = 0.35 * df['z_intensity'] + 0.65 * df['binary_flags']
    bonus = (
        0.15 * ((df['binary_flags'] > 0).astype(float)) +
        0.10 * (df['z_band'] == 'High'))
    df['rule_score'] = np.clip(df['rule_score'] + bonus, 0, 1)

    cols_keep = [
        'Date', 'return', 'vol_ratio', 'ret_z', 'vol_z', 'intraday_range', 'close_open_ret',
        'flag_vol_return', 'flag_bollinger', 'z_band', 'z_intensity', 'binary_flags', 'rule_score'
    ]
    df_rule = df[cols_keep].copy()
    return df_rule

# --- 4. HÀM PHÁT HIỆN BẤT THƯỜNG (MACHINE LEARNING) ---
@st.cache_data
def run_ml_model(df_feat, contamination_rate):
    """
    Chạy mô hình ML (Isolation Forest) để tính ml_score.
    """
    df = df_feat.copy()
    
    features = [
        'log_return', 'vol_ratio', 'range_pct', 'RSI_14',
        'ret_z', 'vol_z', 'volatility_120', 'MACD_hist', 'BB_pos', 'ATR_14'
    ]
    
    X = df[features]
    mask = X.notna().all(axis=1)
    
    # Tạo mảng X_scaled với NaN
    X_scaled = np.full((len(df), len(features)), np.nan)
    
    # Chỉ fit_transform các dòng không có NaN
    scaler = StandardScaler()
    X_scaled[mask] = scaler.fit_transform(X[mask])

    iso = IsolationForest(
        n_estimators=500,
        contamination=contamination_rate,
        random_state=42
    )
    
    # Chỉ fit trên các dòng hợp lệ
    iso.fit(X_scaled[mask])

    # Tính điểm bất thường cho tất cả (NaN sẽ được xử lý bởi decision_function)
    raw = -iso.decision_function(X_scaled).reshape(-1, 1)
    
    # Chuẩn hóa điểm
    scaler_score = MinMaxScaler()
    df['ml_score'] = scaler_score.fit_transform(raw)
    
    # Đặt ml_score thành NaN ở những nơi mask là False
    df.loc[~mask, 'ml_score'] = np.nan

    return df

# --- 5. HÀM KẾT HỢP (ENSEMBLE) VÀ GÁN NHÃN ---
@st.cache_data
def run_ensemble_and_labeling(df_ml, df_rule, threshold):
    """
    Kết hợp rule_score và ml_score, gán nhãn Yes/No và mức độ.
    """
    df_final = pd.merge(df_ml, df_rule[['Date', 'rule_score']], on='Date', how='left')

    # Xử lý NaN (nếu có) trước khi tính điểm
    df_final['ml_score'] = df_final['ml_score'].fillna(0)
    df_final['rule_score'] = df_final['rule_score'].fillna(0)
    
    df_final['anomaly_score'] = 0.4 * df_final['ml_score'] + 0.6 * df_final['rule_score']
    
    df_final['label'] = np.where(df_final['anomaly_score'] >= threshold, 'Yes', 'No')

    def classify_severity(row):
        abs_ret_z = abs(row.get('ret_z', 0))
        vol_z = row.get('vol_z', 0)
        score = row['anomaly_score']

        if (abs_ret_z >= 3) or (vol_z >= 3) or (score >= 0.75):
            return 'High'
        elif (0.55 <= score < 0.75) or (2 <= abs_ret_z < 3) or (2 <= vol_z < 3):
            return 'Medium'
        elif (threshold <= score < 0.55) or (1.5 <= abs_ret_z < 2) or (1.5 <= vol_z < 2):
            return 'Low'
        else:
            return 'Normal'
            
    df_final['severity'] = df_final.apply(classify_severity, axis=1)
    
    stats = {
        "total_days": len(df_final),
        "n_yes": (df_final['label'] == 'Yes').sum(),
        "pct_yes": (df_final['label'] == 'Yes').mean() * 100
    }
    
    return df_final, stats

# --- 6. HÀM GOM CỤM (CLUSTERING) ---
@st.cache_data
def run_clustering(df_final, df_feat):
    """
    Gom cụm các ngày bất thường "Yes" gần nhau.
    """
    final = df_final.copy()
    feat = df_feat.copy()

    # Merge các cột cần thiết
    cols_to_merge = ['Date', 'Close', 'return', 'ret_z', 'vol_z']
    merge_cols = [c for c in cols_to_merge if c in feat.columns and c not in final.columns]
    if 'Date' not in merge_cols:
        merge_cols.append('Date')
        
    if len(merge_cols) > 1:
         final = pd.merge(final, feat[list(set(merge_cols))], on='Date', how='left')


    for n in (1, 3, 5):
        final[f'Close_f{n}'] = final['Close'].shift(-n)
        final[f'post_{n}d'] = (final[f'Close_f{n}'] / final['Close'] - 1.0) * 100.0

    yes = final[final['label'] == 'Yes'].copy()
    if yes.empty:
        return pd.DataFrame(columns=[
            'cluster_id', 'start_date', 'end_date', 'length_days', 'n_high_days',
            'max_vol_z', 'avg_ret_%', 'post_1d_%', 'post_3d_%', 'post_5d_%',
            'pump_dump', 'pump_pct_%', 'dump_pct_%', 'time_to_peak_days', 'time_to_dump_days'
        ])

    yes['diff_days'] = yes['Date'].diff().dt.days
    yes['new_cluster'] = (yes['diff_days'].isna()) | (yes['diff_days'] > 2)
    yes['cluster_id'] = yes['new_cluster'].cumsum()

    clusters = []
    for cid, block in yes.groupby('cluster_id'):
        start_date = block['Date'].iloc[0]
        end_date = block['Date'].iloc[-1]
        length_days = (end_date - start_date).days + 1
        
        n_high_days = (block['severity'] == 'High').sum()
        max_vol_z = block['vol_z'].max()
        avg_ret = block['return'].mean() * 100

        end_idx = block.index[-1]
        post_1d = final.loc[end_idx, 'post_1d']
        post_3d = final.loc[end_idx, 'post_3d']
        post_5d = final.loc[end_idx, 'post_5d']

        pump_dump = 0
        pump_pct = dump_pct = time_to_peak = time_to_dump = np.nan

        if (block['vol_z'] >= 2).any():
            peak_pos = block['Close'].values.argmax()
            peak_close = block['Close'].iloc[peak_pos]
            peak_idx = block.index[peak_pos]
            start_close = block['Close'].iloc[0]

            pump_pct = (peak_close / start_close - 1) * 100
            time_to_peak = (block.loc[block['Close'].idxmax(), 'Date'] - start_date).days

            look = final.iloc[peak_idx + 1: peak_idx + 4].copy()
            if not look.empty:
                min_close = look['Close'].min()
                dump_pct = (min_close / peak_close - 1) * 100
                time_to_dump = (look.loc[look['Close'].idxmin(), 'Date'] - block.loc[peak_idx, 'Date']).days
                if dump_pct <= -5:
                    pump_dump = 1

        clusters.append({
            'cluster_id': cid,
            'start_date': start_date.date(),
            'end_date': end_date.date(),
            'length_days': length_days,
            'n_high_days': n_high_days,
            'max_vol_z': max_vol_z,
            'avg_ret_%': avg_ret,
            'post_1d_%': post_1d,
            'post_3d_%': post_3d,
            'post_5d_%': post_5d,
            'pump_dump': pump_dump,
            'pump_pct_%': pump_pct,
            'dump_pct_%': dump_pct,
            'time_to_peak_days': time_to_peak,
            'time_to_dump_days': time_to_dump
        })

    clusters_df = pd.DataFrame(clusters)
    return clusters_df

# --- 7. HÀM TẠO KẾT LUẬN ---
@st.cache_data
def generate_summary_text(df_final, clusters_df, threshold):
    """
    Tạo văn bản nhận định và kết luận cuối cùng.
    """
    # --- 2. Thống kê cơ bản ---
    abnormal_df = df_final[df_final['label'] == 'Yes']
    n_abnormal = len(abnormal_df)
    total_days = len(df_final)
    pct_abnormal = n_abnormal / total_days * 100
    sev_counts = abnormal_df['severity'].value_counts().reindex(['High', 'Medium', 'Low'], fill_value=0)
    high_n, med_n, low_n = sev_counts['High'], sev_counts['Medium'], sev_counts['Low']

    # --- 3. Số chuỗi và độ dài chuỗi ---
    df_final['group'] = (df_final['label'] != df_final['label'].shift()).cumsum()
    yes_groups = df_final[df_final['label'] == 'Yes'].groupby('group')
    n_clusters = yes_groups.ngroups
    max_streak = yes_groups.size().max() if n_clusters > 0 else 0

    # --- 4. Sau đỉnh: đo dump và hồi (tính theo cụm) ---
    if not clusters_df.empty:
        clusters_df['post_3d_%'] = pd.to_numeric(clusters_df['post_3d_%'], errors='coerce')
        post_mean = clusters_df.loc[clusters_df['post_5d_%'] > 0, 'post_5d_%'].mean()
        crash_ratio = (clusters_df['post_3d_%'] <= -5).mean() * 100
        recovery_ratio = (clusters_df['post_3d_%'] > 0).mean() * 100
    else:
        post_mean = np.nan
        crash_ratio = np.nan
        recovery_ratio = np.nan
    
    # --- 5. Đánh giá tổng quan ---
    avg_vol_z = df_final['vol_z'].mean()
    avg_ret_std = df_final['return'].std()
    long_term_vol = df_final['return'].rolling(120, min_periods=60).std().mean()

    # Gán giá trị mặc định
    conclusion = "Chưa phát hiện dấu hiệu thao túng rõ ràng."
    summary = "Dao động nằm trong phạm vi bình thường của thị trường, không có đợt giảm sâu đáng kể."

    if avg_vol_z < 1.3 and avg_ret_std < 0.018 and long_term_vol < 0.02:
        conclusion = "Cổ phiếu ổn định - khó có khả năng thao túng."
        summary = "Các phiên bất thường xuất hiện ngắn và rải rác, giá hồi phục nhanh sau biến động."
    elif high_n > 25 or pct_abnormal > 25 or (not np.isnan(crash_ratio) and crash_ratio > 30) or (not np.isnan(post_mean) and post_mean < -3) or (not np.isnan(recovery_ratio) and recovery_ratio < 35):
        conclusion = "Có dấu hiệu thao túng đáng kể."
        summary = "Nhiều giai đoạn biến động mạnh, giá giảm sâu và hồi phục yếu - đặc trưng của hành vi thao túng."
    elif pct_abnormal > 15 or high_n > 15 or (not np.isnan(crash_ratio) and crash_ratio > 15):
        conclusion = "Có thể có thao túng, cần theo dõi thêm."
        summary = "Một vài giai đoạn dao động vượt chuẩn, nhưng chưa đủ kéo dài hay nghiêm trọng để kết luận thao túng."

    # --- 7. Viết nhận định ---
    flag_suspicious = False
    flag_manipulated = False
    quant_summary = ""

    if not np.isnan(recovery_ratio):
        # mô tả hành vi giá
        if recovery_ratio < 25:
            recovery_text = "Giá hầu như không hồi phục sau các đợt biến động."
        elif recovery_ratio < 45:
            recovery_text = "Giá hồi phục chậm, thường không lấy lại được đà tăng ngay."
        elif recovery_ratio < 60:
            recovery_text = "Giá hồi phục trung bình, cần thời gian để ổn định trở lại."
        else:
            recovery_text = "Giá hồi phục khá nhanh, thường lấy lại cân bằng chỉ sau vài ngày."

        if crash_ratio < 10:
            crash_text = "Giá ít khi giảm sâu sau các đợt tăng."
        elif crash_ratio < 25:
            crash_text = "Thỉnh thoảng có sụt giảm nhẹ sau các đợt tăng."
        else:
            crash_text = "Thường xuyên xuất hiện các nhịp giảm mạnh trên 5%."

        # -- kiểm tra sức tăng ---
        if post_mean >= 0:
            if post_mean > 3:
                trend_text = f"Sau mỗi biến động, giá trung bình Tăng Mạnh khoảng {post_mean:.2f}%."
                flag_suspicious = True
            elif post_mean > 0.3:
                trend_text = f"Sau mỗi biến động, giá trung bình Tăng Nhẹ khoảng {post_mean:.2f}%."
            else:
                trend_text = f"Sau mỗi biến động, giá gần như không biến động đáng kể ({post_mean:.2f}%)."
        else:
            trend_text = f"Sau mỗi biến động, giá trung bình giảm khoảng {abs(post_mean):.2f}%."

        # -- kiểm tra độ dài chuỗi ---
        if max_streak > 10:
            long = f" lên tới {int(max_streak)} ngày"
            flag_manipulated = True
        elif max_streak >= 7:
            long = f" khá cao : {int(max_streak)} ngày ==> đáng ngờ"
            flag_suspicious = True
        else:
            long = f" {int(max_streak)} (các dịp lễ và sự kiện) --> dao động Ngắn, Bình Thường "

        quant_summary = (
            f"\n- Qua quan sát khoảng {n_clusters} đợt biến động bất thường (mỗi đợt kéo dài trung bình{long})."
            f"\n- {trend_text}"
            f"\n- {crash_text}"
            f"\n- {recovery_text}"
        )
    
    summary = summary.rstrip(".") + "." + quant_summary

    # --- 8. Kết luận ---
    if flag_manipulated:
        conclusion = "Cổ phiếu đã có dấu hiệu bị thao túng rõ ràng - cần đặc biệt cảnh giác."
    elif flag_suspicious:
        conclusion = "Cẩn thận! Cổ phiếu này đang có dấu hiệu bị thao túng nhẹ (pump nhẹ hoặc kéo giá ngắn hạn)."
    elif "ổn định" in conclusion and not np.isnan(recovery_ratio):
        if recovery_ratio < 45:
            conclusion = conclusion.replace("ổn định -", "ổn định, dù sức hồi phục chưa thật mạnh -")

    # Tạo text cho phần thống kê
    stats_text = f"""
    - **Tổng số ngày bất thường:** {n_abnormal} (chiếm {pct_abnormal:.2f}%)
        - High  : {high_n} ngày
        - Medium: {med_n} ngày
        - Low   : {low_n} ngày
    - **Số cụm/chuỗi bất thường:** {n_clusters}
    - **Chuỗi bất thường dài nhất:** {max_streak} ngày
    - **Tỷ lệ hồi phục sau biến động (3 ngày):** {recovery_ratio:.1f}%
    - **Tỷ lệ giảm sâu > 5% (3 ngày):** {crash_ratio:.1f}%
    """
    
    return summary, conclusion, stats_text

# --- 8. CÁC HÀM VẼ BIỂU ĐỒ ---
# (Các hàm này không cần cache vì chúng nhanh)

def plot_price_anomalies(df, clu):
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(df['Date'], df['Close'], lw=1.5, label='Giá đóng cửa')

    if not clu.empty:
        clu_copy = clu.copy()
        clu_copy['start_date'] = pd.to_datetime(clu_copy['start_date'])
        clu_copy['end_date'] = pd.to_datetime(clu_copy['end_date'])
        for _, r in clu_copy.iterrows():
            ax.axvspan(r['start_date'], r['end_date'], color='#90caf9', alpha=0.25)

    def severity_color(s):
        if s == 'High': return '#e53935'
        if s == 'Medium': return '#fb8c00'
        if s == 'Low': return '#f6d32d'
        return '#9e9e9e'

    for sev in ['High', 'Medium', 'Low']:
        m = (df['label'] == 'Yes') & (df['severity'] == sev)
        if m.sum() > 0:
            ax.scatter(df.loc[m, 'Date'], df.loc[m, 'Close'], s=30, color=severity_color(sev), label=sev, zorder=3)

    ax.set_title('Giá đóng cửa và các ngày giao dịch bất thường', fontsize=16)
    ax.set_ylabel('Giá đóng cửa')
    ax.xaxis.set_major_locator(mdates.AutoDateLocator())
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(ax.xaxis.get_major_locator()))
    ax.grid(True, alpha=0.2)
    ax.legend()
    plt.tight_layout()
    return fig

def plot_top15_days(df):
    topn = (df.sort_values('anomaly_score', ascending=False)
            .head(15)
            .sort_values('anomaly_score'))
    labels = topn['Date'].dt.strftime('%d/%m/%Y')

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(labels, topn['anomaly_score'].values, color='#ef5350')
    ax.set_title('Top 15 ngày có điểm bất thường cao nhất')
    ax.set_xlabel('Điểm bất thường (0–1)')
    ax.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    return fig

def plot_calendar_heatmap(df):
    cal = df.copy()
    cal['Tháng'] = cal['Date'].dt.month
    cal['Ngày'] = cal['Date'].dt.day
    pivot = cal.pivot_table(index='Ngày', columns='Tháng', values='anomaly_score', aggfunc='mean')

    fig, ax = plt.subplots(figsize=(10, 6))
    im = ax.imshow(pivot.values, aspect='auto', origin='lower', cmap='YlOrRd')
    plt.colorbar(im, label='Điểm bất thường trung bình')
    ax.set_yticks(ticks=np.arange(len(pivot.index)), labels=pivot.index)
    ax.set_xticks(ticks=np.arange(len(pivot.columns)), labels=pivot.columns)
    ax.set_title('Bản đồ nhiệt: Ngày trong tháng × Tháng (điểm bất thường trung bình)')
    ax.set_xlabel('Tháng')
    ax.set_ylabel('Ngày trong tháng')
    plt.tight_layout()
    return fig

def plot_ret_vol_heatmap(df):
    x = df['ret_z'].fillna(0).values
    y = df['vol_z'].fillna(0).values

    fig, ax = plt.subplots(figsize=(7, 6))
    plt.hist2d(x, y, bins=40, cmap='YlGnBu')
    plt.colorbar(label='Số lượng điểm dữ liệu')
    for thr in [1.5, 2, 3]:
        plt.axvline(thr, ls='--', lw=0.8, color='gray')
        plt.axvline(-thr, ls='--', lw=0.8, color='gray')
        plt.axhline(thr, ls='--', lw=0.8, color='gray')
    ax.set_xlabel('Biến động giá (ret_z)')
    ax.set_ylabel('Biến động khối lượng (vol_z)')
    ax.set_title('Bản đồ nhiệt: Mối quan hệ giữa ret_z và vol_z')
    plt.tight_layout()
    return fig

def plot_severity_barchart(df):
    severity_counts = df['severity'].value_counts().reindex(['High', 'Medium', 'Low', 'Normal'], fill_value=0)

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(severity_counts.index, severity_counts.values, color='#42a5f5')

    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, height + 5, f'{int(height)}',
                ha='center', va='bottom', fontsize=11, fontweight='bold')

    ax.set_title('Số ngày theo mức độ bất thường', fontsize=14, fontweight='bold')
    ax.set_ylabel('Số ngày', fontsize=12)
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    return fig


# =============================================================================
# GIAO DIỆN STREAMLIT (UI)
# =============================================================================

st.title("Dashboard Phân tích Bất thường Cổ phiếu")

# --- THANH BÊN (SIDEBAR) CHO INPUT ---
st.sidebar.header("⚙️ Thiết lập Phân tích")

# 1. Input: Nguồn dữ liệu
st.sidebar.subheader("1. Nguồn Dữ liệu")
data_source = st.sidebar.radio("Chọn nguồn dữ liệu:", ("Tải lên file CSV", "Tải từ Yahoo Finance"))

uploaded_file = None
df_raw = None

if data_source == "Tải lên file CSV":
    uploaded_file = st.sidebar.file_uploader("Chọn file CSV (OHLCV, có cột Date)", type=["csv"])
    if uploaded_file:
        # Tải tạm để lấy tên
        temp_df = pd.read_csv(uploaded_file, nrows=0)
        st.sidebar.success(f"Đã tải lên file. Các cột: {', '.join(temp_df.columns)}")
        # Cần reset con trỏ file sau khi đọc
        uploaded_file.seek(0)
        
elif data_source == "Tải từ Yahoo Finance":
    ticker = st.sidebar.text_input("Mã Ticker (vd: FPT.VN, BTC-USD):", "FPT.VN")
    start_date = st.sidebar.date_input("Ngày bắt đầu:", pd.to_datetime("2020-01-01"))
    end_date = st.sidebar.date_input("Ngày kết thúc:", pd.to_datetime("today"))
    
    if st.sidebar.button("Tải dữ liệu Ticker"):
        try:
            df_yf = yf.download(ticker, start=start_date, end=end_date)
            if df_yf.empty:
                st.sidebar.error("Không tìm thấy dữ liệu cho Ticker này.")
            else:
                df_yf = df_yf[['Open', 'High', 'Low', 'Close', 'Volume']].reset_index()
                df_raw = df_yf
                
                # Chuyển df_raw thành dạng file-like object để dùng chung pipeline
                csv_buffer = io.StringIO()
                df_raw.to_csv(csv_buffer, index=False, encoding='utf-8-sig')
                csv_buffer.seek(0)
                
                # Tạo một đối tượng file "ảo"
                class FakeUploadedFile:
                    def __init__(self, buffer):
                        self._buffer = buffer
                    def read(self):
                        return self._buffer.read()
                    def seek(self, pos):
                        return self._buffer.seek(pos)
                    
                uploaded_file = FakeUploadedFile(csv_buffer)
                st.sidebar.success(f"Đã tải {len(df_raw)} dòng cho {ticker}.")

        except Exception as e:
            st.sidebar.error(f"Lỗi khi tải dữ liệu: {e}")

# 2. Input: Tham số mô hình
st.sidebar.subheader("2. Tham số Mô hình")
contamination_rate = st.sidebar.slider(
    "Tỷ lệ Bất thường (Contamination cho ML)", 
    min_value=0.001, max_value=0.1, value=0.01, step=0.001, format="%.3f",
    help="Tỷ lệ % dự kiến các điểm là bất thường. Tăng lên sẽ khiến mô hình ML nhạy hơn."
)

ensemble_threshold = st.sidebar.slider(
    "Ngưỡng (Threshold) gán nhãn 'Yes'",
    min_value=0.1, max_value=0.7, value=0.4, step=0.01,
    help="Điểm anomaly_score cuối cùng phải vượt qua ngưỡng này để bị gán nhãn 'Yes'."
)

# --- KHU VỰC CHÍNH (MAIN PANEL) HIỂN THỊ OUTPUT ---

if uploaded_file is None:
    st.info("Chào mừng! Vui lòng tải lên file CSV hoặc tải dữ liệu từ Yahoo Finance ở thanh bên trái để bắt đầu phân tích.")
    st.stop()

# --- Chạy toàn bộ pipeline xử lý ---
try:
    df_clean, data_issue_log, df_raw_display, missing_days = load_and_clean_data(uploaded_file)
    
    if df_clean is None or df_clean.empty:
        st.error("Không thể xử lý file. Vui lòng kiểm tra định dạng file.")
        st.stop()

    df_feat = create_features(df_clean)
    
    if df_feat.empty:
        st.warning("Không đủ dữ liệu để tạo đặc trưng (có thể do thời gian quá ngắn hoặc thiếu dữ liệu).")
        st.stop()

    df_rule = run_rule_based(df_feat)
    df_ml = run_ml_model(df_feat, contamination_rate)
    df_final, final_stats = run_ensemble_and_labeling(df_ml, df_rule, ensemble_threshold)
    clusters_df = run_clustering(df_final, df_feat)
    summary_text, conclusion, stats_text = generate_summary_text(df_final, clusters_df, ensemble_threshold)

except Exception as e:
    st.error(f"Đã xảy ra lỗi trong quá trình phân tích: {e}")
    st.exception(e) # In chi tiết lỗi để debug
    st.stop()


# --- Hiển thị kết quả bằng TABS ---
st.header(f"Kết quả Phân tích: {data_source if data_source == 'Tải từ Yahoo Finance' else 'File Uploaded'}")

tab_summary, tab_plots, tab_data_final, tab_data_debug = st.tabs(
    ["📊 Tổng kết & Kết luận", "📈 Biểu đồ Trực quan", "💾 Dữ liệu Kết quả", "🐞 Dữ liệu trung gian & Logs"]
)

# --- TAB 1: TỔNG KẾT ---
with tab_summary:
    st.header("🏁 Kết luận Phân tích")
    st.subheader(f"KẾT LUẬN: {conclusion}")
    
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Thống kê Bất thường")
        st.markdown(stats_text)
        
    with col2:
        st.subheader("Nhận định Chi tiết")
        for line in summary_text.split("\n"):
            if line.strip():
                st.markdown(line.strip())

    st.markdown("---")
    st.subheader("Các Cụm Bất thường (Pump/Dump)")
    st.dataframe(clusters_df)


# --- TAB 2: BIỂU ĐỒ ---
with tab_plots:
    st.header("Biểu đồ Giá và các điểm Bất thường")
    fig1 = plot_price_anomalies(df_final, clusters_df)
    st.pyplot(fig1)
    
    st.markdown("---")
    
    col1, col2 = st.columns(2)
    with col1:
        st.header("Top 15 Ngày Bất thường")
        fig2 = plot_top15_days(df_final)
        st.pyplot(fig2)
        
        st.header("Heatmap: Giá vs Khối lượng (z-score)")
        fig5 = plot_ret_vol_heatmap(df_final)
        st.pyplot(fig5)
        
    with col2:
        st.header("Phân bổ Mức độ Bất thường")
        fig3 = plot_severity_barchart(df_final)
        st.pyplot(fig3)
        
        st.header("Heatmap Lịch (Điểm TB)")
        fig4 = plot_calendar_heatmap(df_final)
        st.pyplot(fig4)


# --- TAB 3: DỮ LIỆU KẾT QUẢ ---
with tab_data_final:
    st.header("Dữ liệu Kết quả Cuối cùng (df_final_output)")
    st.dataframe(df_final)
    st.download_button(
        label="Tải về df_final_output.csv",
        data=df_final.to_csv(index=False, encoding='utf-8-sig'),
        file_name="df_final_output.csv",
        mime="text/csv",
    )
    
    st.header("Dữ liệu các Cụm (clusters)")
    st.dataframe(clusters_df)
    st.download_button(
        label="Tải về clusters.csv",
        data=clusters_df.to_csv(index=False, encoding='utf-8-sig'),
        file_name="clusters.csv",
        mime="text/csv",
    )

# --- TAB 4: DEBUG & LOGS ---
with tab_data_debug:
    st.header("Dữ liệu Gốc (đã tải lên/tải về)")
    st.dataframe(df_raw_display.head(100))

    st.header("Nhật ký Lỗi Dữ liệu (data_issue_log)")
    st.dataframe(data_issue_log)

    st.header("Các ngày bị thiếu dữ liệu (gap > 3 ngày)")
    st.dataframe(missing_days)

    st.header("Dữ liệu sau khi Tạo Đặc trưng (df_feat)")
    st.dataframe(df_feat.head(100))
    
    st.header("Dữ liệu Rule-Based (df_rule)")
    st.dataframe(df_rule.head(100))
    
    st.header("Dữ liệu ML-Based (df_ml)")
    st.dataframe(df_ml.head(100))