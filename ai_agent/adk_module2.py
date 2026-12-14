import asyncio
import os
import sys
from dotenv import load_dotenv

from google.adk.agents import LlmAgent
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.adk.tools.agent_tool import AgentTool
from google.genai import types

# Načtení klíče z .env a odstranění duplicitního GEMINI_API_KEY
load_dotenv(override=True)
os.environ.pop("GEMINI_API_KEY", None)

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../")))
from ai_agent.agent_core import FootballAgent

MODEL_NAME = "gemini-3.5-flash-lite"  # Případně změň jedním řádkem na jiný dostupný model
fb_core = FootballAgent(headless=True)


# ==============================================================================
# POMOCNÁ BRÁNA PRO RIZIKOVÉ NÁSTROJE (Risk Tiers + Human-in-the-loop)
# ==============================================================================
def confirm_risky_action(tier: str, action_name: str, impact: str) -> bool:
    """Pozastaví běh nástroje a vyžádá si potvrzení od uživatele v konzoli."""
    print(f"\n⚠️  [BEZPEČNOSTNÍ BRÁNA | {tier}]")
    print(f"    Akce:  {action_name}")
    print(f"    Dopad: {impact}")
    answer = input("    Povolit spuštění? [a/N]: ").strip().lower()
    return answer in ("a", "ano", "y", "yes")


# ==============================================================================
# TYP 1: VLASTNÍ PYTHON FUNKCE (Rozdělené podle Risk Tier)
# ==============================================================================

# --- TIER 1 (SAFE - jen čtení) ---
def get_upcoming_predictions(days_ahead: int = 7) -> dict:
    """
    Vrátí predikce nadcházejících zápasů z natrénovaných modelů (XGBoost, Poisson)
    včetně EV, VALUE SINGLE a PREMIUM AKO.

    Args:
        days_ahead: Počet dní dopředu (výchozí 7).
    """
    try:
        result = fb_core.predictor.generate_predictions(days_ahead=days_ahead)
        return {"status": "success", "days_ahead": days_ahead, "data": str(result)[:12000]}
    except Exception as e:
        return {"status": "error", "message": str(e)}


def get_shap_analysis(days_ahead: int = 7) -> dict:
    """
    Spočítá a vrátí SHAP analýzu vlivu jednotlivých faktorů (features)
    na predikce nadcházejících zápasů.

    Args:
        days_ahead: Počet dní dopředu (výchozí 7).
    """
    try:
        result = fb_core.analyzer.analyze_upcoming_matches(days_ahead=days_ahead)
        return {"status": "success", "days_ahead": days_ahead, "data": str(result)[:12000]}
    except Exception as e:
        return {"status": "error", "message": str(e)}


# --- TIER 3 (HIGH RISK - mění DB nebo přepisuje modely) ---
def run_database_autofix() -> dict:
    """
    [HIGH RISK] Spustí automatickou opravu databáze: vyčistí URL a sloučí duplicitní záznamy.
    Vyžaduje potvrzení uživatele v konzoli.
    """
    approved = confirm_risky_action(
        tier="TIER 3 - HIGH RISK",
        action_name="DatabaseAutoFixer.resolve_duplicates()",
        impact="Upraví a sloučí duplicitní záznamy přímo v MySQL databázi.",
    )
    if not approved:
        return {
            "status": "cancelled",
            "message": "Uživatel akci zamítl. Databáze nebyla změněna.",
        }

    try:
        fb_core.fixer.resolve_duplicates()
        return {"status": "success", "message": "Samooprava databáze úspěšně proběhla."}
    except Exception as e:
        return {"status": "error", "message": str(e)}


def retrain_ml_models() -> dict:
    """
    [HIGH RISK] Spustí kompletní přetrénování prediktivních modelů (XGBoost, Poisson)
    a přepíše uložené soubory modelů na disku. Vyžaduje potvrzení uživatele.
    """
    approved = confirm_risky_action(
        tier="TIER 3 - HIGH RISK",
        action_name="ModelTrainer.train_all()",
        impact="Náročný výpočet a přepsání stávajících .pkl modelů na disku.",
    )
    if not approved:
        return {
            "status": "cancelled",
            "message": "Uživatel přetrénování zamítl. Původní modely zůstaly zachovány.",
        }

    try:
        result = fb_core.trainer.train_all()
        fb_core._invalidate_caches()
        return {"status": "success", "summary": str(result)[:4000]}
    except Exception as e:
        return {"status": "error", "message": str(e)}


# ==============================================================================
# TYP 4: JINÝ AGENT JAKO NÁSTROJ (AgentTool)
# ==============================================================================
shap_specialist = LlmAgent(
    name="shap_specialist",
    model=MODEL_NAME,
    description="Specialista na vysvětlování ML modelů pomocí SHAP hodnot.",
    instruction=(
        "Jsi datový vědec specializovaný na interpretaci ML modelů (SHAP). "
        "Zavolej nástroj get_shap_analysis a vysvětli česky a srozumitelně, "
        "které konkrétní faktory (forma, obrana, kurzy, ligová DNA) nejvíce táhly "
        "predikci u požadovaných zápasů nahoru nebo dolů."
    ),
    tools=[get_shap_analysis],
)

# Zabalíme specialistu tak, aby pro hlavního agenta vypadal jako běžný nástroj
shap_specialist_tool = AgentTool(agent=shap_specialist)


# ==============================================================================
# HLAVNÍ AGENT (KOORDINÁTOR)
# ==============================================================================
head_analyst = LlmAgent(
    name="football_head_analyst",
    model=MODEL_NAME,
    description="Hlavní fotbalový analytik a správce predikčního systému.",
    instruction=(
        "Jsi hlavní fotbalový analytik. Odpovídáš česky, stručně a věcně.\n"
        "- Pro přehled tipů a kurzů volej get_upcoming_predictions.\n"
        "- Pokud se uživatel ptá PROČ model nějaký zápas tipuje nebo chce rozbor faktorů, "
        "zavolej nástroj shap_specialist.\n"
        "- Pro údržbu DB a přetrénování volej run_database_autofix nebo retrain_ml_models. "
        "Pokud uživatel akci v bezpečnostní bráně zamítne (status='cancelled'), "
        "respektuj to a informuj ho, že se nic nezměnilo."
    ),
    tools=[
        get_upcoming_predictions,
        shap_specialist_tool,  # Typ 4: AgentTool
        run_database_autofix,  # Tier 3 + potvrzení
        retrain_ml_models,     # Tier 3 + potvrzení
    ],
)


# ==============================================================================
# INTERAKTIVNÍ RUNNER
# ==============================================================================
async def main():
    session_service = InMemorySessionService()
    app_name = "football_predictor_m2"
    user_id = "jiri"
    session_id = "session_m2"

    await session_service.create_session(
        app_name=app_name, user_id=user_id, session_id=session_id
    )

    runner = Runner(
        agent=head_analyst,
        app_name=app_name,
        session_service=session_service,
    )

    print("\n✅ Modul 2 připraven. Napiš dotaz (nebo 'konec' pro ukončení).")

    while True:
        user_message = input("\n👤 Ty: ").strip()
        if not user_message or user_message.lower() in ("konec", "exit", "quit"):
            break

        content = types.Content(
            role="user", parts=[types.Part.from_text(text=user_message)]
        )

        for attempt in range(1, 5):
            try:
                async for event in runner.run_async(
                    user_id=user_id, session_id=session_id, new_message=content
                ):
                    if event.get_function_calls():
                        for call in event.get_function_calls():
                            print(f"⚙️  [Volám nástroj]: {call.name}({call.args})")

                    if event.is_final_response() and event.content and event.content.parts:
                        print(f"\n🤖 Agent:\n{event.content.parts[0].text}")
                break  # Úspěch -> vyskočíme z retry smyčky
            except Exception as e:
                if "503" in str(e) and attempt < 4:
                    wait_sec = attempt * 3
                    print(f"⏳ Server přetížen (503), zkouším znovu za {wait_sec} s... (pokus {attempt}/4)")
                    await asyncio.sleep(wait_sec)
                else:
                    raise


if __name__ == "__main__":
    try:
        asyncio.run(main())
    finally:
        fb_core.close_all_browsers()