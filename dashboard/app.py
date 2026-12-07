

import re
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from engine.portfolio_monte_carlo import (
    run_portfolio_monte_carlo,
    DEFAULT_WEIGHTS,
)

from engine.ai_assistant import generate_ai_response


# =========================================================
# PAGE SETTINGS
# =========================================================

st.set_page_config(
    page_title="Indian Stock Market Monte Carlo Simulator",
    page_icon="📈",
    layout="wide",
)

st.title("📈 Indian Stock Market Monte Carlo Simulator")
st.caption("Build a custom portfolio and explore possible future outcomes.")

MAX_STOCKS = 100


# =========================================================
# SEARCHABLE NSE STOCK DATABASE
# =========================================================

STOCK_DATABASE = {
    "RELIANCE.NS": "Reliance Industries",
    "TCS.NS": "Tata Consultancy Services",
    "HDFCBANK.NS": "HDFC Bank",
    "ICICIBANK.NS": "ICICI Bank",
    "SBIN.NS": "State Bank of India",
    "INFY.NS": "Infosys",
    "ITC.NS": "ITC",
    "LT.NS": "Larsen & Toubro",
    "AXISBANK.NS": "Axis Bank",
    "KOTAKBANK.NS": "Kotak Mahindra Bank",
    "BAJFINANCE.NS": "Bajaj Finance",
    "MARUTI.NS": "Maruti Suzuki",
    "SUNPHARMA.NS": "Sun Pharma",
    "TATAMOTORS.NS": "Tata Motors",
    "TATASTEEL.NS": "Tata Steel",
    "HINDUNILVR.NS": "Hindustan Unilever",
    "BHARTIARTL.NS": "Bharti Airtel",
    "ASIANPAINT.NS": "Asian Paints",
    "TITAN.NS": "Titan Company",
    "ULTRACEMCO.NS": "UltraTech Cement",
    "NTPC.NS": "NTPC",
    "POWERGRID.NS": "Power Grid Corporation",
    "ONGC.NS": "ONGC",
    "COALINDIA.NS": "Coal India",
    "BEL.NS": "Bharat Electronics",
    "HAL.NS": "Hindustan Aeronautics",
    "GRSE.NS": "Garden Reach Shipbuilders",
    "BHEL.NS": "BHEL",
    "IRFC.NS": "Indian Railway Finance Corporation",
    "RVNL.NS": "Rail Vikas Nigam",
    "PFC.NS": "Power Finance Corporation",
    "RECLTD.NS": "REC Limited",
    "IOC.NS": "Indian Oil Corporation",
    "BPCL.NS": "Bharat Petroleum",
    "GAIL.NS": "GAIL India",
    "ADANIPORTS.NS": "Adani Ports",
    "ADANIENT.NS": "Adani Enterprises",
    "JSWSTEEL.NS": "JSW Steel",
    "HINDALCO.NS": "Hindalco Industries",
    "WIPRO.NS": "Wipro",
    "HCLTECH.NS": "HCL Technologies",
    "TECHM.NS": "Tech Mahindra",
    "LTIM.NS": "LTIMindtree",
    "ETERNAL.NS": "Eternal",
    "TRENT.NS": "Trent",
    "DMART.NS": "Avenue Supermarts",
    "PIDILITIND.NS": "Pidilite Industries",
    "DABUR.NS": "Dabur India",
    "GODREJCP.NS": "Godrej Consumer Products",
    "BRITANNIA.NS": "Britannia Industries",
    "NESTLEIND.NS": "Nestle India",
    "CIPLA.NS": "Cipla",
    "DRREDDY.NS": "Dr Reddys Laboratories",
    "DIVISLAB.NS": "Divis Laboratories",
    "APOLLOHOSP.NS": "Apollo Hospitals",
    "MAXHEALTH.NS": "Max Healthcare",
    "M&M.NS": "Mahindra & Mahindra",
    "HEROMOTOCO.NS": "Hero MotoCorp",
    "EICHERMOT.NS": "Eicher Motors",
    "BAJAJ-AUTO.NS": "Bajaj Auto",
    "TVSMOTOR.NS": "TVS Motor",
    "INDIGO.NS": "InterGlobe Aviation",
    "INDUSINDBK.NS": "IndusInd Bank",
    "BANKBARODA.NS": "Bank of Baroda",
    "CANBK.NS": "Canara Bank",
    "UNIONBANK.NS": "Union Bank of India",
    "IDFCFIRSTB.NS": "IDFC First Bank",
    "FEDERALBNK.NS": "Federal Bank",
    "YESBANK.NS": "Yes Bank",
    "BANDHANBNK.NS": "Bandhan Bank",
    "AUROPHARMA.NS": "Aurobindo Pharma",
    "LUPIN.NS": "Lupin",
    "BIOCON.NS": "Biocon",
    "TORNTPHARM.NS": "Torrent Pharmaceuticals",
    "ABB.NS": "ABB India",
    "SIEMENS.NS": "Siemens",
    "CGPOWER.NS": "CG Power",
    "POLYCAB.NS": "Polycab India",
    "KEI.NS": "KEI Industries",
    "DIXON.NS": "Dixon Technologies",
    "PERSISTENT.NS": "Persistent Systems",
    "COFORGE.NS": "Coforge",
    "MPHASIS.NS": "Mphasis",
    "OFSS.NS": "Oracle Financial Services",
    "KPITTECH.NS": "KPIT Technologies",
    "TATACONSUM.NS": "Tata Consumer Products",
    "TATAPOWER.NS": "Tata Power",
    "TATAELXSI.NS": "Tata Elxsi",
    "TATACHEM.NS": "Tata Chemicals",
    "MOTHERSON.NS": "Samvardhana Motherson",
    "BOSCHLTD.NS": "Bosch",
    "ASHOKLEY.NS": "Ashok Leyland",
    "JINDALSTEL.NS": "Jindal Steel & Power",
    "SAIL.NS": "Steel Authority of India",
    "NMDC.NS": "NMDC",
    "VEDL.NS": "Vedanta",
    "HAVELLS.NS": "Havells India",
    "VOLTAS.NS": "Voltas",
    "CROMPTON.NS": "Crompton Greaves Consumer",
    "IRCTC.NS": "IRCTC",
    "CONCOR.NS": "Container Corporation of India",
    "NAUKRI.NS": "Info Edge",
    "INDHOTEL.NS": "Indian Hotels Company",
    "LODHA.NS": "Macrotech Developers",
    "OBEROIRLTY.NS": "Oberoi Realty",
    "DLF.NS": "DLF",
    "GODREJPROP.NS": "Godrej Properties",
    "PHOENIXLTD.NS": "Phoenix Mills",
    "SBILIFE.NS": "SBI Life Insurance",
    "HDFCLIFE.NS": "HDFC Life Insurance",
    "ICICIPRULI.NS": "ICICI Prudential Life",
    "HDFCAMC.NS": "HDFC Asset Management",
    "MCX.NS": "Multi Commodity Exchange",
    "BSE.NS": "BSE",
    "CDSL.NS": "Central Depository Services",
    "ANGELONE.NS": "Angel One",
}


# =========================================================
# HELPER FUNCTIONS
# =========================================================

def normalize_ticker(raw_ticker):
    ticker = raw_ticker.strip().upper()

    if not ticker:
        return None

    if not ticker.endswith(".NS"):
        ticker += ".NS"

    if not re.fullmatch(r"[A-Z0-9&-]+\.NS", ticker):
        return None

    return ticker


def parse_manual_tickers(text):
    if not text.strip():
        return [], []

    raw_items = re.split(r"[,;\s]+", text.strip())

    valid = []
    invalid = []

    for item in raw_items:
        if not item:
            continue

        ticker = normalize_ticker(item)

        if ticker is None:
            invalid.append(item)
        elif ticker not in valid:
            valid.append(ticker)

    return valid, invalid


def make_equal_weights(tickers):
    if not tickers:
        return {}

    base_weight = round(100.0 / len(tickers), 2)

    weights = {
        ticker: base_weight
        for ticker in tickers
    }

    difference = round(100.0 - sum(weights.values()), 2)

    weights[tickers[-1]] = round(
        weights[tickers[-1]] + difference,
        2,
    )

    return weights


def format_inr(value):
    return f"₹{value:,.2f}"


# =========================================================
# SIDEBAR: SIMULATION SETTINGS
# =========================================================

st.sidebar.header("⚙️ Simulation Settings")

initial_investment = st.sidebar.number_input(
    "Initial Investment (₹)",
    min_value=1000,
    max_value=1000000000,
    value=1000000,
    step=10000,
)

simulations = st.sidebar.selectbox(
    "Number of Simulations",
    [1000, 5000, 10000, 25000, 50000],
    index=2,
)

investment_years = st.sidebar.selectbox(
    "Investment Horizon",
    [1, 2, 3, 5, 10],
    index=3,
)

historical_period = st.sidebar.selectbox(
    "Historical Data Period",
    ["2y", "5y", "10y"],
    index=1,
)

trading_days = investment_years * 252

st.sidebar.caption(
    f"Simulation period: {investment_years} year(s), "
    f"or approximately {trading_days} trading days."
)


# =========================================================
# STOCK SELECTION: DATABASE + MANUAL ENTRY
# =========================================================

st.sidebar.divider()
st.sidebar.header("📊 Build Your Portfolio")

st.sidebar.caption(
    "Search the stock database, enter your own NSE tickers, or use both."
)

default_tickers = list(DEFAULT_WEIGHTS.keys())

database_selection = st.sidebar.multiselect(
    "Search and select stocks",
    options=list(STOCK_DATABASE.keys()),
    default=[
        ticker for ticker in default_tickers
        if ticker in STOCK_DATABASE
    ],
    format_func=lambda ticker: (
        f"{STOCK_DATABASE[ticker]} ({ticker.replace('.NS', '')})"
    ),
    help="Search using a company name or NSE ticker symbol.",
)

manual_text = st.sidebar.text_area(
    "Add stocks manually",
    placeholder="Example:\nITC\nLT\nTATAPOWER\nHINDALCO",
    help="Enter NSE symbols separated by commas, spaces, or new lines. The app adds .NS automatically.",
)

manual_tickers, invalid_tickers = parse_manual_tickers(manual_text)

selected_tickers = []

for ticker in database_selection + manual_tickers:
    if ticker not in selected_tickers:
        selected_tickers.append(ticker)

if invalid_tickers:
    st.sidebar.error(
        "Invalid ticker format: " + ", ".join(invalid_tickers)
    )

if len(selected_tickers) > MAX_STOCKS:
    st.sidebar.error(
        f"You selected {len(selected_tickers)} stocks. "
        f"The maximum allowed is {MAX_STOCKS}."
    )

st.sidebar.metric(
    "Selected Stocks",
    f"{len(selected_tickers)} / {MAX_STOCKS}",
)

if selected_tickers:
    with st.sidebar.expander("View selected stocks"):
        for ticker in selected_tickers:
            company_name = STOCK_DATABASE.get(ticker, "Manual ticker")
            st.write(f"• {company_name} — {ticker}")


# =========================================================
# MAIN PAGE: PORTFOLIO ALLOCATION
# =========================================================

st.header("1. Portfolio Allocation")

if not selected_tickers:
    st.info(
        "Select stocks from the searchable database or add NSE tickers manually."
    )
    st.stop()

if len(selected_tickers) > MAX_STOCKS:
    st.warning("Please reduce your selection to 100 stocks or fewer.")
    st.stop()

st.write(
    f"You have selected **{len(selected_tickers)} stocks**. "
    "Now assign a percentage of your investment to each stock."
)

equal_weights = make_equal_weights(selected_tickers)

default_allocation = {}

for ticker in selected_tickers:
    if ticker in DEFAULT_WEIGHTS:
        default_allocation[ticker] = round(
            DEFAULT_WEIGHTS[ticker] * 100,
            2,
        )
    else:
        default_allocation[ticker] = equal_weights[ticker]


# Reset allocation button
if st.button("Reset allocation to equal weights"):

    equal_weights = make_equal_weights(selected_tickers)

    for ticker in selected_tickers:
        st.session_state[f"weight_{ticker}"] = equal_weights[ticker]


# Create missing widget values
for ticker in selected_tickers:
    key = f"weight_{ticker}"

    if key not in st.session_state:
        st.session_state[key] = default_allocation[ticker]


with st.form("portfolio_allocation_form"):

    st.subheader("Set Stock Weights")

    weight_columns = st.columns(2)

    for index, ticker in enumerate(selected_tickers):

        column = weight_columns[index % 2]

        company_name = STOCK_DATABASE.get(ticker, "Manual stock")

        with column:
            st.number_input(
                f"{company_name} ({ticker}) — Weight %",
                min_value=0.0,
                max_value=100.0,
                step=0.5,
                key=f"weight_{ticker}",
            )

    submitted = st.form_submit_button(
        "🚀 Run Monte Carlo Simulation",
        use_container_width=True,
    )


# =========================================================
# RUN SIMULATION
# =========================================================

if submitted:

    allocation_percentages = {
        ticker: float(st.session_state[f"weight_{ticker}"])
        for ticker in selected_tickers
    }

    total_weight = sum(allocation_percentages.values())

    if total_weight <= 0:
        st.error("Your total portfolio allocation must be greater than 0%.")
        st.stop()

    if not np.isclose(total_weight, 100.0, atol=0.01):
        st.error(
            f"Your allocation currently totals {total_weight:.2f}%. "
            "Please adjust it to exactly 100%."
        )
        st.stop()

    weights_dict = {
        ticker: weight / 100.0
        for ticker, weight in allocation_percentages.items()
    }

    progress = st.progress(0, text="Preparing your portfolio...")

    try:

        progress.progress(20, text="Downloading historical stock data...")

        results = run_portfolio_monte_carlo(
            initial_investment=float(initial_investment),
            simulations=int(simulations),
            trading_days=int(trading_days),
            period=historical_period,
            weights_dict=weights_dict,
        )

        progress.progress(100, text="Simulation completed.")

        st.session_state["simulation_results"] = results
        st.session_state["simulation_weights"] = weights_dict

        progress.empty()

        st.success("Monte Carlo simulation completed successfully!")

    except Exception as error:

        progress.empty()

        st.error("The simulation could not be completed.")
        st.exception(error)


# =========================================================
# DISPLAY RESULTS
# =========================================================

if "simulation_results" not in st.session_state:
    st.info("Set your portfolio allocation and click Run Monte Carlo Simulation.")
    st.stop()

results = st.session_state["simulation_results"]

portfolio_values = results["portfolio_values"]
final_values = results["final_values"]
starting_value = results["initial_investment"]


# =========================================================
# 2. SUMMARY METRICS
# =========================================================

st.divider()
st.header("2. Portfolio Results")

metric1, metric2, metric3, metric4 = st.columns(4)

metric1.metric(
    "Initial Investment",
    format_inr(starting_value),
)

metric2.metric(
    "Mean Final Value",
    format_inr(results["mean_final_value"]),
)

metric3.metric(
    "Median Final Value",
    format_inr(results["median_final_value"]),
)

metric4.metric(
    "Probability of Profit",
    f"{results['profit_probability']:.2f}%",
)

metric5, metric6, metric7, metric8 = st.columns(4)

metric5.metric(
    "5th Percentile",
    format_inr(results["percentile_5"]),
)

metric6.metric(
    "95th Percentile",
    format_inr(results["percentile_95"]),
)

metric7.metric(
    "Annualized Return",
    f"{results['annual_return'] * 100:.2f}%",
)

metric8.metric(
    "Annualized Volatility",
    f"{results['annual_volatility'] * 100:.2f}%",
)


# =========================================================
# 3. RISK ANALYSIS
# =========================================================

st.divider()
st.header("3. Risk Analysis")

risk1, risk2, risk3 = st.columns(3)

risk1.metric(
    "95% Value at Risk",
    format_inr(results["var_95"]),
)

risk2.metric(
    "95% Conditional VaR",
    format_inr(results["cvar_95"]),
)

risk3.metric(
    "Mean Maximum Drawdown",
    f"{results['mean_maximum_drawdown']:.2f}%",
)

st.metric(
    "Worst Simulated Maximum Drawdown",
    f"{results['worst_maximum_drawdown']:.2f}%",
)


# =========================================================
# 4. MONTE CARLO FORECAST
# =========================================================

st.divider()
st.header("4. Monte Carlo Simulation Forecast")

percentile_5 = np.percentile(portfolio_values, 5, axis=1)
median_path = np.percentile(portfolio_values, 50, axis=1)
percentile_95 = np.percentile(portfolio_values, 95, axis=1)
mean_path = np.mean(portfolio_values, axis=1)

days = np.arange(portfolio_values.shape[0])

forecast_fig = go.Figure()

forecast_fig.add_trace(
    go.Scatter(
        x=days,
        y=percentile_95,
        mode="lines",
        line=dict(width=0),
        name="95th Percentile",
        showlegend=False,
    )
)

forecast_fig.add_trace(
    go.Scatter(
        x=days,
        y=percentile_5,
        mode="lines",
        line=dict(width=0),
        fill="tonexty",
        name="5th–95th Percentile Range",
        fillcolor="rgba(0, 150, 255, 0.15)",
    )
)

forecast_fig.add_trace(
    go.Scatter(
        x=days,
        y=median_path,
        mode="lines",
        name="Median Forecast",
        line=dict(width=2),
    )
)

forecast_fig.add_trace(
    go.Scatter(
        x=days,
        y=mean_path,
        mode="lines",
        name="Average Forecast",
        line=dict(width=2, dash="dash"),
    )
)

forecast_fig.add_hline(
    y=starting_value,
    line_dash="dot",
    annotation_text="Initial Investment",
)

forecast_fig.update_layout(
    xaxis_title="Trading Days",
    yaxis_title="Portfolio Value (₹)",
    hovermode="x unified",
    height=550,
)

st.plotly_chart(forecast_fig, use_container_width=True)

st.caption(
    "The shaded region represents the 5th to 95th percentile of simulated "
    "portfolio values at each time step. It is not a guaranteed range."
)


# =========================================================
# 5. SAMPLE SIMULATION PATHS
# =========================================================

st.divider()
st.header("5. Individual Simulation Paths")

paths_fig = go.Figure()

sample_size = min(50, portfolio_values.shape[1])

for index in range(sample_size):

    paths_fig.add_trace(
        go.Scatter(
            x=days,
            y=portfolio_values[:, index],
            mode="lines",
            line=dict(width=1),
            opacity=0.35,
            showlegend=False,
        )
    )

paths_fig.add_hline(
    y=starting_value,
    line_dash="dash",
    annotation_text="Initial Investment",
)

paths_fig.update_layout(
    xaxis_title="Trading Days",
    yaxis_title="Portfolio Value (₹)",
    height=500,
)

st.plotly_chart(paths_fig, use_container_width=True)


# =========================================================
# 6. ADVANCED PROBABILITY ANALYSIS
# =========================================================

st.divider()
st.header("6. Advanced Probability Analysis")

simulated_returns = (
    (final_values / starting_value) - 1
) * 100

target_return = st.slider(
    "Choose your target return (%)",
    min_value=5,
    max_value=200,
    value=50,
    step=5,
)

target_amount = starting_value * (1 + target_return / 100)

goal_probability = np.mean(final_values >= target_amount) * 100

loss_probability = np.mean(final_values < starting_value) * 100

break_even_probability = np.mean(final_values >= starting_value) * 100

double_probability = np.mean(final_values >= starting_value * 2) * 100

prob1, prob2, prob3 = st.columns(3)

prob1.metric(
    f"Probability of {target_return}% Return",
    f"{goal_probability:.2f}%",
)

prob2.metric(
    "Probability of Losing Money",
    f"{loss_probability:.2f}%",
)

prob3.metric(
    "Probability of Doubling Money",
    f"{double_probability:.2f}%",
)

st.write(
    f"Your target portfolio value is **{format_inr(target_amount)}**."
)

probability_fig = px.histogram(
    x=simulated_returns,
    nbins=50,
    histnorm="probability",
    labels={
        "x": "Simulated Portfolio Return (%)",
        "y": "Probability per Bin",
    },
    title="Distribution of Simulated Portfolio Returns",
)

probability_fig.add_vline(
    x=0,
    line_dash="dash",
    annotation_text="Break-even",
)

probability_fig.add_vline(
    x=target_return,
    line_dash="dash",
    annotation_text="Target Return",
)

probability_fig.update_layout(height=450)

st.plotly_chart(probability_fig, use_container_width=True)

st.subheader("Downside Probability")

downside_rows = []

for loss_level in [10, 20, 30, 40, 50]:

    probability = np.mean(simulated_returns <= -loss_level) * 100

    downside_rows.append({
        "Loss Threshold": f"{loss_level}%",
        "Probability": f"{probability:.2f}%",
    })

st.dataframe(
    pd.DataFrame(downside_rows),
    use_container_width=True,
    hide_index=True,
)

st.subheader("Upside Probability")

upside_rows = []

for gain_level in [10, 20, 30, 50, 75, 100]:

    probability = np.mean(simulated_returns >= gain_level) * 100

    upside_rows.append({
        "Return Threshold": f"{gain_level}%",
        "Probability": f"{probability:.2f}%",
    })

st.dataframe(
    pd.DataFrame(upside_rows),
    use_container_width=True,
    hide_index=True,
)

best_outcome = np.max(final_values)
worst_outcome = np.min(final_values)
average_return = np.mean(simulated_returns)

outcome1, outcome2, outcome3 = st.columns(3)

outcome1.metric("Best Simulated Outcome", format_inr(best_outcome))
outcome2.metric("Worst Simulated Outcome", format_inr(worst_outcome))
outcome3.metric("Average Simulated Return", f"{average_return:.2f}%")


# =========================================================
# 7. FINAL VALUE DISTRIBUTION
# =========================================================

st.divider()
st.header("7. Final Portfolio Value Distribution")

hist_fig = px.histogram(
    x=final_values,
    nbins=60,
    labels={
        "x": "Final Portfolio Value (₹)",
        "y": "Number of Simulations",
    },
    title="Distribution of Final Portfolio Values",
)

hist_fig.add_vline(
    x=starting_value,
    line_dash="dash",
    annotation_text="Initial Investment",
)

hist_fig.update_layout(height=450)

st.plotly_chart(hist_fig, use_container_width=True)


# =========================================================
# 8. CORRELATION MATRIX
# =========================================================

st.divider()
st.header("8. Stock Correlation Matrix")

correlation_matrix = results["correlation_matrix"]

correlation_fig = px.imshow(
    correlation_matrix,
    text_auto=".2f",
    aspect="auto",
    color_continuous_scale="RdBu_r",
    zmin=-1,
    zmax=1,
    title="Historical Stock Return Correlation",
)

correlation_fig.update_layout(height=650)

st.plotly_chart(correlation_fig, use_container_width=True)

st.caption(
    "Correlation measures how historical stock returns moved in relation "
    "to one another. It does not guarantee future relationships."
)


# =========================================================
# 9. PORTFOLIO ALLOCATION
# =========================================================

st.divider()
st.header("9. Portfolio Allocation")

simulated_weights = results["weights_dict"]

allocation_df = pd.DataFrame({
    "Ticker": list(simulated_weights.keys()),
    "Weight": [
        weight * 100
        for weight in simulated_weights.values()
    ],
})

allocation_df["Company"] = allocation_df["Ticker"].map(
    lambda ticker: STOCK_DATABASE.get(ticker, "Manual stock")
)

allocation_fig = px.pie(
    allocation_df,
    names="Ticker",
    values="Weight",
    title="Portfolio Allocation by Stock",
    hover_data=["Company"],
)

st.plotly_chart(allocation_fig, use_container_width=True)

st.dataframe(
    allocation_df[
        ["Company", "Ticker", "Weight"]
    ].sort_values("Weight", ascending=False),
    use_container_width=True,
    hide_index=True,
)


# =========================================================
# 10. DOWNLOAD RESULTS
# =========================================================

st.divider()
st.header("10. Download Simulation Results")

download_df = pd.DataFrame({
    "Final Portfolio Value": final_values,
    "Final Return (%)": simulated_returns,
})

csv_data = download_df.to_csv(index=False).encode("utf-8")

st.download_button(
    label="📥 Download Simulation Results (CSV)",
    data=csv_data,
    file_name="monte_carlo_portfolio_results.csv",
    mime="text/csv",
)


# =========================================================
# 11. PORTFOLIO SUMMARY
# =========================================================

st.divider()
st.header("11. Simulation Summary")

st.write(f"**Number of stocks:** {len(results['tickers'])}")
st.write(f"**Number of simulations:** {results['simulations']:,}")
st.write(f"**Investment horizon:** {results['trading_days'] // 252} year(s)")
st.write(f"**Historical data period:** {historical_period}")
st.write(f"**Initial investment:** {format_inr(starting_value)}")
st.write(f"**Mean final value:** {format_inr(results['mean_final_value'])}")
st.write(f"**Median final value:** {format_inr(results['median_final_value'])}")

st.divider()

st.warning(
    "Disclaimer: This simulator uses historical data and mathematical "
    "assumptions to generate hypothetical outcomes. It does not predict "
    "the market or guarantee returns. Results are not investment advice."
)


# =========================================================
# 12. LOCAL AI PORTFOLIO ASSISTANT
# =========================================================

st.divider()
st.header("🤖 AI Portfolio Assistant")

st.caption(
    "Powered by Ollama + Qwen2.5:3B running locally on your computer."
)

st.write(
    "Ask questions about your Monte Carlo simulation, "
    "portfolio allocation, returns and risk."
)

# Initialize chat history
if "ai_chat_history" not in st.session_state:
    st.session_state["ai_chat_history"] = []

# Display previous messages
for message in st.session_state["ai_chat_history"]:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat input
user_question = st.chat_input(
    "Ask Qwen about your portfolio..."
)

if user_question:

    st.session_state["ai_chat_history"].append({
        "role": "user",
        "content": user_question,
    })

    with st.chat_message("user"):
        st.markdown(user_question)

    with st.chat_message("assistant"):

        with st.spinner("Qwen is analysing your portfolio..."):

            try:

                ai_response = generate_ai_response(
                    question=user_question,
                    results=results,
                    weights_dict=results.get("weights_dict"),
                )

                st.markdown(ai_response)

            except Exception as error:

                ai_response = (
                    "I could not connect to the local AI assistant. "
                    "Please check that Ollama is running and try again.\n\n"
                    f"Error: {error}"
                )

                st.error(ai_response)

    st.session_state["ai_chat_history"].append({
        "role": "assistant",
        "content": ai_response,
    })


# Clear chat button
if st.button("🗑️ Clear AI Chat"):

    st.session_state["ai_chat_history"] = []

    st.rerun()

