import asyncio
import os
import sys
from dotenv import load_dotenv

from google.adk.agents import LlmAgent
from google.adk.memory import InMemoryMemoryService
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.adk.tools import load_memory
from google.adk.tools.tool_context import ToolContext
from google.genai import types

load_dotenv(override=True)
os.environ.pop("GEMINI_API_KEY", None)

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../")))
from ai_agent.agent_core import FootballAgent

# ==============================================================================
# VÝMĚNA MODELU JEDNÍM ŘÁDKEM (Nativní Gemini vs. LiteLLM)
# ==============================================================================
# USE_LITELLM = False  # Změň na True, pokud máš nainstalovaný litellm a API klíč v .env
USE_LITELLM = True

if USE_LITELLM:
    from google.adk.models.lite_llm import LiteLlm

    ACTIVE_MODEL = LiteLlm(
        model="gemini/gemini-3.5-flash-lite",
        api_key=os.getenv("GOOGLE_API_KEY"),
    )
else:
    ACTIVE_MODEL = "gemini-3.5-flash-lite"

fb_core = FootballAgent(headless=True)


# ==============================================================================
# NÁSTROJE PRACUJÍCÍ SE SESSION STATE (ToolContext)
# ==============================================================================
def save_betting_profile(
    bankroll_czk: float,
    min_ev: float,
    favorite_league: str,
    tool_context: ToolContext,
) -> dict:
    """
    Uloží sázkařský profil uživatele do sdíleného stavu (user state), aby se jím
    agent řídil i v budoucích konverzacích.

    Args:
        bankroll_czk: Celkový bankroll uživatele v Kč (např. 10000).
        min_ev: Minimální požadovaná kladná hodnota EV (např. 0.10).
        favorite_league: Preferovaná fotbalová liga (např. 'Bundesliga', 'Fortuna liga').
    """
    tool_context.state["user:bankroll_czk"] = bankroll_czk
    tool_context.state["user:min_ev"] = min_ev
    tool_context.state["user:favorite_league"] = favorite_league
    return {
        "status": "saved",
        "bankroll_czk": bankroll_czk,
        "min_ev": min_ev,
        "favorite_league": favorite_league,
    }


def get_upcoming_predictions(days_ahead: int = 7, tool_context: ToolContext = None) -> dict:
    """
    Vygeneruje predikce nadcházejících zápasů z lokálních modelů (XGBoost, Poisson).

    Args:
        days_ahead: Počet dní dopředu (výchozí 7).
    """
    try:
        result = fb_core.predictor.generate_predictions(days_ahead=days_ahead)
        if tool_context:
            # Uložíme si jen do aktuální session (bez prefixu user:)
            tool_context.state["last_days_ahead"] = days_ahead
        return {"status": "success", "days_ahead": days_ahead, "data": str(result)[:12000]}
    except Exception as e:
        return {"status": "error", "message": str(e)}


# ==============================================================================
# AGENT S PŘÍSTUPEM KE STATE A DLOUHODOBÉ PAMĚTI (load_memory)
# ==============================================================================
football_analyst = LlmAgent(
    name="football_analyst_m3",
    model=ACTIVE_MODEL,
    description="Fotbalový analytik s pamětí profilu a historií minulých konverzací.",
    instruction=(
        "Jsi zkušený fotbalový analytik. Odpovídáš česky, stručně a věcně.\n\n"
        "Aktuálně uložený profil uživatele (pokud je prázdný, ještě nebyl nastaven):\n"
        "- Bankroll (Kč): {user:bankroll_czk?}\n"
        "- Minimální EV: {user:min_ev?}\n"
        "- Preferovaná liga: {user:favorite_league?}\n\n"
        "Pravidla:\n"
        "1. Pokud uživatel zmíní svůj bankroll, minimální EV nebo oblíbenou ligu, "
        "ulož je pomocí nástroje save_betting_profile.\n"
        "2. Při dotazu na nadcházející zápasy zavolej get_upcoming_predictions a výsledek "
        "vyfiltruj nebo okomentuj podle uživatelova profilu (včetně doporučeného vkladu "
        "max 2 % z bankrollu, pokud je bankroll znám).\n"
        "3. Pokud se uživatel ptá na něco, co jste probírali v minulé konverzaci, "
        "zavolej nástroj load_memory."
    ),
    tools=[save_betting_profile, get_upcoming_predictions, load_memory],
)


# ==============================================================================
# INTERAKTIVNÍ SPRÁVCE SESSIONS A PAMĚTI
# ==============================================================================
async def main():
    session_service = InMemorySessionService()
    memory_service = InMemoryMemoryService()

    app_name = "football_predictor_m3"
    user_id = "jiri"
    session_counter = 1
    current_session_id = f"session_{session_counter}"
    known_sessions = [current_session_id]

    await session_service.create_session(
        app_name=app_name, user_id=user_id, session_id=current_session_id
    )

    runner = Runner(
        agent=football_analyst,
        app_name=app_name,
        session_service=session_service,
        memory_service=memory_service,
    )

    print(f"\n✅ Modul 3 připraven | Model: {ACTIVE_MODEL} | Aktivní vlákno: {current_session_id}")
    print("   Příkazy: /nova (uloží do paměti a založí nové vlákno), /seznam, /prepni <id>, /stav, konec")

    while True:
        user_message = input(f"\n👤 Ty [{current_session_id}]: ").strip()
        if not user_message or user_message.lower() in ("konec", "exit", "quit"):
            break

        # --- Příkaz /stav: náhled do session.state ---
        if user_message == "/stav":
            session = await session_service.get_session(
                app_name=app_name, user_id=user_id, session_id=current_session_id
            )
            print(f"🧠 Aktuální session.state ({current_session_id}): {dict(session.state)}")
            continue

        # --- Příkaz /seznam: přehled vláken ---
        if user_message == "/seznam":
            print(f"📂 Existující sessions: {', '.join(known_sessions)} (aktivní: {current_session_id})")
            continue

        # --- Příkaz /prepni <id>: návrat ke starší konverzaci ---
        if user_message.startswith("/prepni "):
            target = user_message.split(" ", 1)[1].strip()
            if target in known_sessions:
                current_session_id = target
                print(f"🔄 Přepnuto zpět na vlákno: {current_session_id}")
            else:
                print(f"❌ Session '{target}' neexistuje. Dostupné: {', '.join(known_sessions)}")
            continue

        # --- Příkaz /nova: archivace do Memory + nová čistá session ---
        if user_message == "/nova":
            old_session = await session_service.get_session(
                app_name=app_name, user_id=user_id, session_id=current_session_id
            )
            await memory_service.add_session_to_memory(old_session)
            print(f"💾 Vlákno '{current_session_id}' bylo uloženo do dlouhodobé paměti (MemoryService).")

            session_counter += 1
            current_session_id = f"session_{session_counter}"
            known_sessions.append(current_session_id)
            await session_service.create_session(
                app_name=app_name, user_id=user_id, session_id=current_session_id
            )
            print(f"✨ Založeno nové čisté vlákno: {current_session_id}")
            continue

        # --- Standardní dotaz na agenta (s retry proti 503) ---
        content = types.Content(
            role="user", parts=[types.Part.from_text(text=user_message)]
        )

        for attempt in range(1, 5):
            try:
                async for event in runner.run_async(
                    user_id=user_id, session_id=current_session_id, new_message=content
                ):
                    if event.get_function_calls():
                        for call in event.get_function_calls():
                            print(f"⚙️  [Volám nástroj]: {call.name}({call.args})")

                    if event.is_final_response() and event.content and event.content.parts:
                        text_parts = [
                            p.text for p in event.content.parts if getattr(p, "text", None)
                        ]
                        if text_parts:
                            print(f"\n🤖 Agent:\n{''.join(text_parts)}")
                break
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