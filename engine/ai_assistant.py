
import requests
import numpy as np

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL_NAME = "qwen2.5:3b"


def generate_ai_response(question, results, weights_dict=None):
    """
    Generate an AI explanation using Monte Carlo simulation results.
    """

    if not question.strip():
        return "Please enter a question."

    # Extract portfolio information
    initial_investment = results["initial_investment"]
    mean_final_value = results["mean_final_value"]
    median_final_value = results["median_final_value"]
    profit_probability = results["profit_probability"]
    annual_return = results["annual_return"]
    annual_volatility = results["annual_volatility"]
    var_95 = results["var_95"]
    cvar_95 = results["cvar_95"]
    mean_drawdown = results["mean_maximum_drawdown"]
    worst_drawdown = results["worst_maximum_drawdown"]

    # Portfolio allocation
    if weights_dict is None:
        weights_dict = results.get("weights_dict", {})

    allocation_text = "\n".join(
        [
            f"{ticker}: {weight * 100:.2f}%"
            for ticker, weight in weights_dict.items()
        ]
    )

    # Prepare compact portfolio context
    portfolio_context = f"""
PORTFOLIO SIMULATION RESULTS

Initial Investment: ₹{initial_investment:,.2f}

Number of Stocks: {len(results['tickers'])}

Number of Simulations: {results['simulations']:,}

Investment Horizon: {results['trading_days'] / 252:.1f} years

Mean Final Portfolio Value: ₹{mean_final_value:,.2f}

Median Final Portfolio Value: ₹{median_final_value:,.2f}

Probability of Profit: {profit_probability:.2f}%

Annualized Historical Return: {annual_return * 100:.2f}%

Annualized Historical Volatility: {annual_volatility * 100:.2f}%

95% Value at Risk: ₹{var_95:,.2f}

95% Conditional Value at Risk: ₹{cvar_95:,.2f}

Mean Maximum Drawdown: {mean_drawdown:.2f}%

Worst Simulated Maximum Drawdown: {worst_drawdown:.2f}%

PORTFOLIO ALLOCATION:
{allocation_text}
"""

    system_prompt = """
You are an AI quantitative finance assistant.

Your job is to explain Monte Carlo portfolio simulation results
in simple, clear English.

Rules:
1. Use the supplied portfolio data.
2. Explain financial terms in simple English.
3. Identify important risks.
4. Never guarantee investment returns.
5. Do not invent financial data.
6. Clearly distinguish historical statistics from simulated outcomes.
7. If the data is insufficient, say so.
8. Do not claim that a stock is good or bad without sufficient evidence.
9. Do not present yourself as a SEBI-registered investment adviser.
10. Keep answers structured and useful.
"""

    payload = {
        "model": MODEL_NAME,
        "messages": [
            {
                "role": "system",
                "content": system_prompt + "\n\n" + portfolio_context,
            },
            {
                "role": "user",
                "content": question,
            },
        ],
        "stream": False,
        "options": {
            "temperature": 0.3,
        },
    }

    try:
        response = requests.post(
            OLLAMA_URL,
            json=payload,
            timeout=180,
        )

        response.raise_for_status()

        response_data = response.json()

        return response_data["message"]["content"]

    except requests.exceptions.ConnectionError:
        return (
            "Cannot connect to Ollama. "
            "Please make sure Ollama is running."
        )

    except requests.exceptions.Timeout:
        return (
            "The AI model took too long to respond. "
            "Please try again."
        )

    except requests.exceptions.RequestException as error:
        return f"Ollama API error: {error}"

    except (KeyError, TypeError, ValueError):
        return "The AI returned an unexpected response."
