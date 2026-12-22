WEIGHT_PRESETS = {
    "균형형(10/10/10/10/10)": {'ma': 10, 'ichi': 10, 'rsi': 10, 'macd': 10, 'bb': 10},
    "추세돌파형(이평·일목강화)": {'ma': 15, 'ichi': 15, 'rsi': 5, 'macd': 10, 'bb': 5},
    "모멘텀형(RSI·MACD강화)": {'ma': 5, 'ichi': 5, 'rsi': 15, 'macd': 15, 'bb': 10},
    "눌림목반등형(볼밴·RSI강화)": {'ma': 10, 'ichi': 5, 'rsi': 15, 'macd': 5, 'bb': 15},
}

def run_auto_optimizer(df_raw: pd.DataFrame):
    results = []
    for p_name, w in WEIGHT_PRESETS.items():
        df_scored = calc_scores(df_raw, w)
        for entry_s in range(30, 46, 5):
            for hold_d in range(5, 16, 5):
                for tp_p, sl_p in [(6.0, 3.0), (8.0, 4.0), (10.0, 5.0)]:
                    t_df = run_backtest(df_scored, entry_s, hold_d, tp_p, sl_p)
                    if len(t_df) >= 8:
                        win_rate = (len(t_df[t_df['수익률(%)'] > 0]) / len(t_df)) * 100
                        cum_ret = ((1 + t_df['수익률(%)'] / 100).prod() - 1) * 100
                        avg_ret = t_df['수익률(%)'].mean()
                        results.append({
                            "전략유형": p_name,
                            "진입점수": entry_s,
                            "보유일": hold_d,
                            "익절(%)": tp_p,
                            "손절(%)": sl_p,
                            "매매횟수": len(t_df),
                            "승률(%)": round(win_rate, 1),
                            "평균수익(%)": round(avg_ret, 2),
                            "2년누적(%)": round(cum_ret, 1)
                        })
    if not results:
        return pd.DataFrame()
    return pd.DataFrame(results).sort_values(by=["2년누적(%)", "승률(%)"], ascending=False).head(5).reset_index(drop=True)

def render_backtest_tab(stocks_df, sel):
    c1, c2 = st.columns(2)
    w_ma = c1.slider("이동평균선 배점", 0, 20, st.session_state['w']['ma'])
    w_ichi = c2.slider("일목균형표 배점", 0, 20, st.session_state['w']['ichi'])
    w_rsi = c1.slider("RSI 배점", 0, 20, st.session_state['w']['rsi'])
    w_macd = c2.slider("MACD 배점", 0, 20, st.session_state['w']['macd'])
    w_bb = c1.slider("볼린저밴드 배점", 0, 20, st.session_state['w']['bb'])
    st.session_state['w'] = {'ma': w_ma, 'ichi': w_ichi, 'rsi': w_rsi, 'macd': w_macd, 'bb': w_bb}
    max_w = sum(st.session_state['w'].values())

    m1, m2 = st.columns(2)
    entry_s = m1.slider("매수 진입 기준(점 이상)", 10, max(10, max_w), min(st.session_state['entry_s'], max_w))
    hold_d = m2.slider("보유 기간(거래일)", 3, 20, st.session_state['hold_d'])
    tp_p = m1.slider("익절 목표(%)", 2.0, 25.0, st.session_state['tp_p'], 0.5)
    sl_p = m2.slider("손절 제한(%)", 1.0, 15.0, st.session_state['sl_p'], 0.5)
    st.session_state.update({'entry_s': entry_s, 'hold_d': hold_d, 'tp_p': tp_p, 'sl_p': sl_p})

    col_btn1, col_btn2 = st.columns(2)
    run_manual = col_btn1.button("🧪 현재 설정 백테스트", type="primary", use_container_width=True)
    run_auto = col_btn2.button("🤖 AI 최적 세팅 찾기", use_container_width=True)

    if run_manual:
        if not sel:
            st.warning("먼저 맨 위에서 종목을 선택해 주세요!")
            return
        row = stocks_df[stocks_df['Display'] == sel].iloc[0]
        with st.spinner(f"'{row['Name']}' 과거 2년 시뮬레이션 중..."):
            df_bt = calc_scores(get_chart_data(row['Code'], 800), st.session_state['w'])
            t_df = run_backtest(df_bt, entry_s, hold_d, tp_p, sl_p)
        st.divider()
        if t_df.empty:
            st.warning("조건을 만족한 매수 신호가 없습니다. 진입 기준 점수를 낮춰보세요.")
        else:
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("매매 횟수", f"{len(t_df)}회")
            k2.metric("승률", f"{(len(t_df[t_df['수익률(%)'] > 0]) / len(t_df)) * 100:.1f}%")
            k3.metric("평균 수익", f"{t_df['수익률(%)'].mean():+.2f}%")
            k4.metric("2년 누적", f"{((1 + t_df['수익률(%)'] / 100).prod() - 1) * 100:+.1f}%")
            t_df['누적자산'] = 100 * (1 + t_df['수익률(%)'] / 100).cumprod()
            st.line_chart(t_df.set_index('매도일')['누적자산'])
            st.dataframe(t_df.drop(columns=['누적자산']), use_container_width=True)

    if run_auto:
        if not sel:
            st.warning("먼저 맨 위에서 종목을 선택해 주세요!")
            return
        row = stocks_df[stocks_df['Display'] == sel].iloc[0]
        with st.spinner(f"'{row['Name']}' 108가지 전략 조합 자동 탐색 중..."):
            raw_df = get_chart_data(row['Code'], 800)
            st.session_state['top5_df'] = run_auto_optimizer(raw_df)
            st.session_state['opt_stock'] = row['Name']

    if 'top5_df' in st.session_state and not st.session_state['top5_df'].empty:
        top5 = st.session_state['top5_df']
        st.divider()
        st.subheader(f"🏆 '{st.session_state.get('opt_stock', '')}' 최적 세팅 TOP 5")
        st.dataframe(top5, use_container_width=True)

        options = [f"{i+1}위: {r['전략유형']} | 진입 {r['진입점수']}점 | {r['보유일']}일 | +{r['익절(%)']}%/-{r['손절(%)']}%" for i, r in top5.iterrows()]
        picked = st.selectbox("적용할 세팅 순위 선택:", options)
        if st.button("⚡ 선택한 최적 세팅 즉시 적용 (스윙분석 연동)", type="primary", use_container_width=True):
            idx = options.index(picked)
            best = top5.iloc[idx]
            st.session_state['w'] = WEIGHT_PRESETS[best['전략유형']].copy()
            st.session_state['entry_s'] = int(best['진입점수'])
            st.session_state['hold_d'] = int(best['보유일'])
            st.session_state['tp_p'] = float(best['익절(%)'])
            st.session_state['sl_p'] = float(best['손절(%)'])
            st.rerun()

st.title("📈 1~2주 단기 스윙 AI & 백테스트")
stocks_df = get_krx_stocks()
sel = st.selectbox("종목명 검색/선택:", options=stocks_df['Display'].tolist(), index=None, placeholder="예: 삼성전자, SK하이닉스...")

if 'w' not in st.session_state:
    st.session_state['w'] = {'ma': 10, 'ichi': 10, 'rsi': 10, 'macd': 10, 'bb': 10}
if 'entry_s' not in st.session_state:
    st.session_state.update({'entry_s': 36, 'hold_d': 10, 'tp_p': 8.0, 'sl_p': 4.0})

tab1, tab2 = st.tabs(["🔍 실시간 스윙 분석", "📊 과거 2년 백테스트 & 수정"])
with tab1:
    w = st.session_state['w']
    st.caption(f"현재 적용 배점: 이평({w['ma']}) · 일목({w['ichi']}) · RSI({w['rsi']}) · MACD({w['macd']}) · 볼밴({w['bb']}) | 권장 매수기준: 차트 {st.session_state['entry_s']}점 이상 / 목표 +{st.session_state['tp_p']}% / 손절 -{st.session_state['sl_p']}%")
    render_realtime_tab(stocks_df, sel)
with tab2:
    render_backtest_tab(stocks_df, sel)
