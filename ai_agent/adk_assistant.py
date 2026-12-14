import asyncio
import os
import sys
from dotenv import load_dotenv

from google.adk.agents import LlmAgent
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

# Načtení GOOGLE_API_KEY z .env
load_dotenv(override=True)

# Zajištění importu tvého stávajícího agenta
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../")))
from ai_agent.agent_core import FootballAgent

# Inicializace tvého stávajícího projektu (bez otevírání prohlížečů)
fb_core = FootballAgent(headless=True)


# --- NÁSTROJ (TOOL): Docstring a typové anotace jsou pro LLM schéma ---
def get_upcoming_predictions(days_ahead: int = 7) -> dict:
    """
    Vygeneruje predikce nadcházejících fotbalových zápasů pomocí natrénovaných
    ML modelů (XGBoost a Poisson) a vrátí výsledky včetně pravděpodobností a kurzů.

    Args:
        days_ahead: Počet dní dopředu, pro které se mají zápasy predikovat (výchozí 7).

    Returns:
        Slovník s výsledky predikcí nebo chybovou zprávou.
    """
    try:
        result = fb_core.predictor.generate_predictions(days_ahead=days_ahead)
        # Převedeme na bezpečný výstup pro LLM (pokud result není čistý dict/JSON)
        return {"status": "success", "days_ahead": days_ahead, "data": str(result)}
    except Exception as e:
        return {"status": "error", "message": str(e)}


# --- 1. LlmAgent ---
football_analyst = LlmAgent(
    name="football_analyst",
    model="gemini-3.5-flash-lite",
    description="Fotbalový analytik s přístupem k lokálním ML predikcím.",
    instruction=(
        "Jsi zkušený fotbalový datový analytik. Odpovídáš česky, stručně a věcně. "
        "Když se uživatel ptá na nadcházející zápasy, tipy nebo predikce, "
        "VŽDY nejprve zavolej nástroj get_upcoming_predictions. "
        "Nevymýšlej si vlastní zápasy ani kurzy."
    ),
    tools=[get_upcoming_predictions],
)


# --- 2. Runner, Session a pomocná funkce chat() (async/await) ---
async def main():
    session_service = InMemorySessionService()
    app_name = "football_predictor_app"
    user_id = "user_1"
    session_id = "session_1"

    await session_service.create_session(
        app_name=app_name, user_id=user_id, session_id=session_id
    )

    runner = Runner(
        agent=football_analyst,
        app_name=app_name,
        session_service=session_service,
    )

    async def chat(user_message: str):
        print(f"\n👤 Ty: {user_message}")
        content = types.Content(
            role="user", parts=[types.Part.from_text(text=user_message)]
        )

        # Runner vrací asynchronní proud událostí (Events)
        async for event in runner.run_async(
            user_id=user_id, session_id=session_id, new_message=content
        ):
            # Vypíšeme si, když se agent rozhodne zavolat náš nástroj
            if event.get_function_calls():
                for call in event.get_function_calls():
                    print(f"⚙️ [Agent volá nástroj]: {call.name}({call.args})")

            # Finální odpověď pro uživatele
            if event.is_final_response() and event.content and event.content.parts:
                print(f"🤖 Agent: {event.content.parts[0].text}")

    # Testovací konverzace
    await chat("Ahoj, jaké zápasy vypadají nejlépe na nejbližší 3 dny?")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    finally:
        fb_core.close_all_browsers()