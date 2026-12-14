import asyncio
import os
import sys
from dotenv import load_dotenv

from google.adk.agents import LlmAgent, LoopAgent, ParallelAgent, SequentialAgent
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.adk.tools.agent_tool import AgentTool
from google.adk.tools.tool_context import ToolContext
from google.genai import types

load_dotenv(override=True)
os.environ.pop("GEMINI_API_KEY", None)

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../")))
from ai_agent.agent_core import FootballAgent

# Nativní Gemini integrace (rychlejší a bez varování LiteLLM při více voláních)
MODEL_NAME = "gemini-3.5-flash-lite"
fb_core = FootballAgent(headless=True)


# ==============================================================================
# NÁSTROJE (TOOLS) NAPOJENÉ NA TVŮJ agent_core.py
# ==============================================================================
def get_upcoming_predictions(days_ahead: int = 7) -> dict:
    """Vrátí predikce nadcházejících zápasů z ML modelů (XGBoost, Poisson) včetně EV."""
    try:
        result = fb_core.predictor.generate_predictions(days_ahead=days_ahead)
        return {"status": "success", "days_ahead": days_ahead, "data": str(result)[:6000]}
    except Exception as e:
        return {"status": "error", "message": str(e)}


def get_shap_analysis(days_ahead: int = 7) -> dict:
    """Vrátí SHAP analýzu vlivu faktorů (forma, obrana, ligová DNA) pro nadcházející zápasy."""
    try:
        result = fb_core.analyzer.analyze_upcoming_matches(days_ahead=days_ahead)
        return {"status": "success", "days_ahead": days_ahead, "data": str(result)[:6000]}
    except Exception as e:
        return {"status": "error", "message": str(e)}


def get_backtest_summary() -> dict:
    """Spustí backtest strategie a vrátí historickou výkonnost a ROI po ligách."""
    try:
        result = fb_core.backtester.run_backtest()
        return {"status": "success", "data": str(result)[:6000]}
    except Exception as e:
        return {"status": "error", "message": str(e)}


def check_database_integrity() -> dict:
    """Zkontroluje integritu a duplicity tabulek fixtures, prepared_datasets a prepared_fixtures."""
    report = {}
    for table in ("fixtures", "prepared_datasets", "prepared_fixtures"):
        try:
            res = fb_core.data_debugger.check_table(table)
            report[table] = str(res)[:2000] if res else "Prázdná nebo nedostatek dat."
        except Exception as e:
            report[table] = f"Chyba: {e}"
    return {"status": "success", "tables": report}


def approve_ticket(reason: str, tool_context: ToolContext) -> dict:
    """
    Schválí navržený tiket a OKAMŽITĚ UKONČÍ revizní smyčku (LoopAgent).
    Volej POUZE tehdy, když tiket splňuje všechna pravidla kontroly.

    Args:
        reason: Stručné odůvodnění, proč tiket prošel kontrolou.
    """
    # Klíčový mechanismus ADK pro ukončení LoopAgent před dosažením max_iterations
    tool_context.actions.escalate = True
    return {"status": "approved", "reason": reason}


# ==============================================================================
# FÁZE 1: PARALLEL AGENT (Souběžný sběr dat na whiteboard)
# ==============================================================================
predictions_analyst = LlmAgent(
    name="predictions_analyst",
    model=MODEL_NAME,
    description="Získává ML predikce a EV nadcházejících zápasů.",
    instruction=(
        "Zavolej nástroj get_upcoming_predictions (pokud uživatel zadal počet dní, použij ho, "
        "jinak 7) a stručně shrň nejlepší VALUE SINGLE a PREMIUM AKO příležitosti včetně EV a ligy."
    ),
    tools=[get_upcoming_predictions],
    output_key="predictions_data",  # Zápis na whiteboard
)

shap_analyst = LlmAgent(
    name="shap_analyst",
    model=MODEL_NAME,
    description="Získává SHAP vysvětlení klíčových faktorů predikcí.",
    instruction=(
        "Zavolej nástroj get_shap_analysis (stejný horizont dní jako požadoval uživatel, jinak 7) "
        "a stručně vypiš hlavní pozitivní i rizikové faktory pro nadcházející zápasy."
    ),
    tools=[get_shap_analysis],
    output_key="shap_data",  # Zápis na whiteboard
)

backtest_analyst = LlmAgent(
    name="backtest_analyst",
    model=MODEL_NAME,
    description="Získává výsledky historického backtestu a ROI strategie.",
    instruction=(
        "Zavolej nástroj get_backtest_summary a ve 4–5 odrážkách shrň, které ligy mají "
        "historicky nejlepší ROI a kde je strategie slabší nebo riziková."
    ),
    tools=[get_backtest_summary],
    output_key="backtest_data",  # Zápis na whiteboard
)

research_parallel = ParallelAgent(
    name="research_parallel",
    description="Souběžně spustí analýzu predikcí, SHAP faktorů a historického backtestu.",
    sub_agents=[predictions_analyst, shap_analyst, backtest_analyst],
)


# ==============================================================================
# FÁZE 2: LOOP AGENT (Generátor vs. Kritik – max 3 iterace)
# ==============================================================================
ticket_generator = LlmAgent(
    name="ticket_generator",
    model=MODEL_NAME,
    description="Sestavuje a upravuje návrh sázkového tiketu z dat na whiteboardu.",
    instruction=(
        "Jsi stratég pro sestavení tiketu. Pracuj VÝHRADNĚ s daty z whiteboardu:\n"
        "--- PREDIKCE ---\n{predictions_data?}\n"
        "--- SHAP FAKTORY ---\n{shap_data?}\n"
        "--- BACKTEST ROI ---\n{backtest_data?}\n\n"
        "Pokud níže existuje zpětná vazba od kritika, BEZPODMÍNEČNĚ podle ní návrh oprav:\n"
        "--- VÝTKY KRITIKA ---\n{critic_feedback?}\n\n"
        "Pravidla pro tiket:\n"
        "1. Vyber maximálně 3 nejlepší zápasy (Value Single) s nejvyšším EV.\n"
        "2. Ke každému zápasu uveď ligu, EV, hlavní důvod ze SHAP a poznámku z backtestu ligy.\n"
        "3. Navrhni procentuální vklad (max 2 % bankrollu na zápas) a krátké upozornění na riziko.\n"
        "Piš česky a stručně."
    ),
    output_key="draft_ticket",  # Přepisuje návrh tiketu na whiteboardu v každé iteraci
)

ticket_critic = LlmAgent(
    name="ticket_critic",
    model=MODEL_NAME,
    description="Přísný risk manažer, který kontroluje návrh tiketu proti tvrdým datům.",
    instruction=(
        "Jsi přísný risk manažer (Kritik). Zkontroluj tento návrh tiketu:\n"
        "--- NÁVRH TIKETU ---\n{draft_ticket?}\n\n"
        "Porovnej ho proti podkladům:\n"
        "--- PREDIKCE ---\n{predictions_data?}\n"
        "--- BACKTEST ---\n{backtest_data?}\n\n"
        "Kontrolní seznam:\n"
        "1. Obsahuje tiket nejvýše 3 zápasy a všechny reálně pocházejí z PREDIKCÍ?\n"
        "2. Má každý vybraný zápas uvedenou konkrétní hodnotu EV a zdůvodnění ze SHAP?\n"
        "3. Zohledňuje návrh silné/slabé ligy z BACKTESTU?\n"
        "4. Je u každého zápasu jasný návrh vkladu (max 2 % bankrollu)?\n\n"
        "ROZHODNUTÍ:\n"
        "- Pokud JAKÝKOLIV bod chybí nebo nesedí, napiš konkrétní, stručný seznam oprav "
        "(a NEVOLEJ approve_ticket).\n"
        "- Pokud tiket splňuje všechny 4 body, ZAVOLEJ nástroj approve_ticket a stručně to potvrď."
    ),
    tools=[approve_ticket],
    output_key="critic_feedback",
)

refinement_loop = LoopAgent(
    name="refinement_loop",
    description="Iterativně ladí návrh tiketu mezi Generátorem a Kritikem.",
    sub_agents=[ticket_generator, ticket_critic],
    max_iterations=3,
)


# ==============================================================================
# FÁZE 3: FINÁLNÍ EDITOR A VNOŘENÉ WORKFLOW (SequentialAgent)
# ==============================================================================
final_editor = LlmAgent(
    name="final_editor",
    model=MODEL_NAME,
    description="Vydá finální schválený tiket uživateli.",
    instruction=(
        "Připrav čistý, přehledný finální výstup pro uživatele z tohoto schváleného návrhu:\n"
        "{draft_ticket?}\n\n"
        "Na závěr jedním řádkem zmiň, co potvrdil risk manažer ({critic_feedback?}). "
        "Odpovídej česky v přehledném Markdownu."
    ),
)

betting_pipeline = SequentialAgent(
    name="betting_pipeline",
    description=(
        "Kompletní hloubková analýza a tvorba víkendového tiketu: souběžně načte predikce, "
        "SHAP i backtest, vyladí tiket s kritikem a vydá finální doporučení."
    ),
    sub_agents=[research_parallel, refinement_loop, final_editor],
)


# ==============================================================================
# UKÁZKA 1: TRANSFER KONVERZACE (samostatný sub-agent pro diagnostiku DB)
# ==============================================================================
diagnostics_specialist = LlmAgent(
    name="diagnostics_specialist",
    model=MODEL_NAME,
    description="Specialista na diagnostiku a integritu databázových tabulek (fixtures, datasets).",
    instruction=(
        "Jsi databázový diagnostik projektu football-data-client. Odpovídáš česky.\n"
        "Použij nástroj check_database_integrity a přehledně shrň stav tabulek.\n"
        "Pokud se uživatel následně zeptá na sázky, tikety nebo predikce, "
        "předej konverzaci zpět agentovi head_coordinator."
    ),
    tools=[check_database_integrity],
)


# ==============================================================================
# UKÁZKA 2: AGENT TOOL (rychlý specialista bez předání řízení konverzace)
# ==============================================================================
quick_shap_agent = LlmAgent(
    name="quick_shap_agent",
    model=MODEL_NAME,
    description="Rychlý jednorázový rozbor SHAP faktorů pro konkrétní zápas.",
    instruction=(
        "Zavolej get_shap_analysis a ve 3–4 bodech vysvětli hlavní faktory "
        "pro zápas, na který se koordinátor ptá."
    ),
    tools=[get_shap_analysis],
)
quick_shap_tool = AgentTool(agent=quick_shap_agent)


# ==============================================================================
# HLAVNÍ KOORDINÁTOR (Spojuje Transfer i AgentTool)
# ==============================================================================
head_coordinator = LlmAgent(
    name="head_coordinator",
    model=MODEL_NAME,
    description="Hlavní koordinátor fotbalového predikčního systému.",
    instruction=(
        "Jsi hlavní koordinátor fotbalového systému. Odpovídáš česky.\n"
        "Rozhoduj, jak dotaz odbavit:\n"
        "1. Pokud uživatel chce kompletní analýzu, sestavit tiket nebo prověřit tipy s backtestem "
        "a kritikem -> předej řízení (transfer) na sub-agenta `betting_pipeline`.\n"
        "2. Pokud chce uživatel zkontrolovat databázi, duplicity nebo integritu tabulek -> "
        "předej řízení (transfer) na sub-agenta `diagnostics_specialist`.\n"
        "3. Pokud chce jen rychlé vysvětlení SHAP faktorů k jednomu konkrétnímu zápasu bez "
        "celého tiketu -> zavolej nástroj `quick_shap_agent` (řízení si nech pro sebe)."
    ),
    tools=[quick_shap_tool],                                # AgentTool (zůstává u kormidla)
    sub_agents=[betting_pipeline, diagnostics_specialist],  # Transfer konverzace
)


# ==============================================================================
# INTERAKTIVNÍ RUNNER S ŽIVÝM SLEDOVÁNÍM ORCHESTRACE
# ==============================================================================
FINAL_VISIBLE_AGENTS = {"head_coordinator", "final_editor", "diagnostics_specialist"}


async def main():
    session_service = InMemorySessionService()
    app_name = "football_predictor_m4"
    user_id = "jiri"
    session_id = "session_m4"

    await session_service.create_session(
        app_name=app_name, user_id=user_id, session_id=session_id
    )

    runner = Runner(
        agent=head_coordinator,
        app_name=app_name,
        session_service=session_service,
    )

    print("\n✅ Modul 4 (Multiagentní orchestrace) připraven.")
    print("   Příkazy: /tabule (zobrazí obsah whiteboardu), konec")

    while True:
        user_message = input("\n👤 Ty: ").strip()
        if not user_message or user_message.lower() in ("konec", "exit", "quit"):
            break

        if user_message == "/tabule":
            session = await session_service.get_session(
                app_name=app_name, user_id=user_id, session_id=session_id
            )
            print("\n📋 [WHITEBOARD - klíče v session.state]:")
            for k, v in session.state.items():
                preview = str(v).replace("\n", " ")[:140]
                print(f"   • {k}: {preview}...")
            continue

        content = types.Content(
            role="user", parts=[types.Part.from_text(text=user_message)]
        )

        for attempt in range(1, 5):
            try:
                async for event in runner.run_async(
                    user_id=user_id, session_id=session_id, new_message=content
                ):
                    author = event.author or "system"

                    # Sledujeme volání nástrojů i transfery mezi agenty
                    if event.get_function_calls():
                        for call in event.get_function_calls():
                            icon = "🔀" if call.name == "transfer_to_agent" else "⚙️ "
                            print(f"{icon} [{author}] -> {call.name}({call.args})")

                    # Sledujeme textové výstupy jednotlivých agentů
                    if event.is_final_response() and event.content and event.content.parts:
                        text = "".join(
                            p.text for p in event.content.parts if getattr(p, "text", None)
                        ).strip()
                        if not text:
                            continue

                        if author in FINAL_VISIBLE_AGENTS:
                            print(f"\n🤖 [{author}]:\n{text}")
                        else:
                            # Mezikrok na whiteboardu zobrazíme jen jako kompaktní náhled
                            snippet = text.replace("\n", " ")[:160]
                            print(f"   📝 [{author} zapsal na whiteboard]: {snippet}...")
                break
            except Exception as e:
                err = str(e)
                if ("503" in err or "429" in err) and attempt < 4:
                    wait_sec = attempt * 4
                    print(f"⏳ API zaneprázdněno ({err[:40]}), zkouším za {wait_sec} s... ({attempt}/4)")
                    await asyncio.sleep(wait_sec)
                else:
                    raise


if __name__ == "__main__":
    try:
        asyncio.run(main())
    finally:
        fb_core.close_all_browsers()