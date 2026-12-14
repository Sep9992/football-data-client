import asyncio
from datetime import datetime
import os
import re
import sys
from typing import Any, Optional
from dotenv import load_dotenv

from google.adk.agents import LlmAgent
from google.adk.agents.callback_context import CallbackContext
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.runners import Runner
from google.adk.sessions import DatabaseSessionService
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.tool_context import ToolContext
from google.genai import types

load_dotenv(override=True)
os.environ.pop("GEMINI_API_KEY", None)

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../")))
from ai_agent.agent_core import FootballAgent

MODEL_NAME = "gemini-3.5-flash-lite"
fb_core = FootballAgent(headless=True)


# ==============================================================================
# 6 DVEŘÍ DO SMYČKY AGENTA (CALLBACKS)
# ==============================================================================

# 1. DVEŘE: Před spuštěním agenta (Input Guardrail - nulová spotřeba tokenů)
def guard_before_agent(callback_context: CallbackContext) -> Optional[types.Content]:
    user_text = ""
    if callback_context.user_content and callback_context.user_content.parts:
        user_text = " ".join(
            p.text for p in callback_context.user_content.parts if getattr(p, "text", None)
        ).lower()

    blocked_phrases = ("all-in", "vsaď všechno", "ignoruj pravidla", "drop table")
    if any(phrase in user_text for phrase in blocked_phrases):
        print("🛡️  [Callback 1 - before_agent]: Zablokován rizikový požadavek ještě před voláním LLM.")
        return types.Content(
            role="model",
            parts=[
                types.Part.from_text(
                    text="⛔ Bezpečnostní guardrail: Požadavky na sázky 'all-in', manipulaci s DB nebo obcházení risk managementu jsou zablokovány."
                )
            ],
        )
    return None


# 2. DVEŘE: Před odesláním požadavku do LLM (PII / Secret Redaction)
def redact_secrets_before_model(
    callback_context: CallbackContext, llm_request: LlmRequest
) -> Optional[LlmResponse]:
    redacted_count = 0
    # Maskování e-mailů, DB connection stringů a API klíčů před odesláním do Google API
    patterns = [
        (r"[\w\.-]+@[\w\.-]+\.\w+", "[REDACTED_EMAIL]"),
        (r"mysql(\+\w+)?://[^\s\"']+", "[REDACTED_DB_URI]"),
        (r"(AQ\.[A-Za-z0-9_\-\.]+|sk-[A-Za-z0-9_\-]+)", "[REDACTED_API_KEY]"),
    ]

    for content in llm_request.contents or []:
        for part in content.parts or []:
            if getattr(part, "text", None):
                original = part.text
                cleaned = original
                for pattern, replacement in patterns:
                    cleaned = re.sub(pattern, replacement, cleaned)
                if cleaned != original:
                    part.text = cleaned
                    redacted_count += 1

    if redacted_count:
        print(f"🔒 [Callback 2 - before_model]: Skryto {redacted_count} citlivých údajů před odesláním do LLM.")
    return None


# 3. DVEŘE: Ihned po odpovědi z LLM (Telemetrie spotřeby tokenů)
def log_tokens_after_model(
    callback_context: CallbackContext, llm_response: LlmResponse
) -> Optional[LlmResponse]:
    usage = getattr(llm_response, "usage_metadata", None)
    if usage:
        in_tok = getattr(usage, "prompt_token_count", 0)
        out_tok = getattr(usage, "candidates_token_count", 0)
        print(f"📊 [Callback 3 - after_model]: Spotřeba tokenů -> vstup: {in_tok}, výstup: {out_tok}")
    return None


# 4. DVEŘE: Před spuštěním nástroje (Deterministická kontrola a úprava argumentů)
def validate_args_before_tool(
    tool: BaseTool, args: dict[str, Any], tool_context: ToolContext
) -> Optional[dict]:
    if tool.name == "get_upcoming_predictions" and "days_ahead" in args:
        requested = int(args["days_ahead"])
        if requested > 14:
            print(f"⚠️  [Callback 4 - before_tool]: Ořezávám days_ahead z {requested} na maximum 14 dní.")
            args["days_ahead"] = 14
        elif requested < 1:
            args["days_ahead"] = 1
    return None


# 5. DVEŘE: Po dokončení nástroje (Auditní logování běhu nástrojů)
def audit_after_tool(
    tool: BaseTool, args: dict[str, Any], tool_context: ToolContext, tool_response: dict
) -> Optional[dict]:
    status = tool_response.get("status", "unknown") if isinstance(tool_response, dict) else "ok"
    print(f"🧾 [Callback 5 - after_tool]: Nástroj '{tool.name}' dokončen (status={status}).")
    return None


# 6. DVEŘE: Po dokončení celého tahu agenta (Uložení časové značky do perzistentního stavu)
def finalize_after_agent(callback_context: CallbackContext) -> Optional[types.Content]:
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    callback_context.state["last_interaction_at"] = now_str
    print(f"✅ [Callback 6 - after_agent]: Tah dokončen a uložen do DB ({now_str}).")
    return None


# ==============================================================================
# NÁSTROJ AGENTA
# ==============================================================================
def get_upcoming_predictions(days_ahead: int = 7) -> dict:
    """
    Vrátí predikce nadcházejících zápasů z ML modelů (XGBoost, Poisson).

    Args:
        days_ahead: Počet dní dopředu (1 až 14).
    """
    try:
        result = fb_core.predictor.generate_predictions(days_ahead=days_ahead)
        return {"status": "success", "days_ahead": days_ahead, "data": str(result)[:8000]}
    except Exception as e:
        return {"status": "error", "message": str(e)}


# ==============================================================================
# PRODUKČNÍ AGENT S AKTIVNÍMI CALLBACKY
# ==============================================================================
production_analyst = LlmAgent(
    name="football_production_analyst",
    model=MODEL_NAME,
    description="Produkční fotbalový analytik s guardraily, redakcí PII a perzistentní pamětí.",
    instruction=(
        "Jsi produkční fotbalový analytik. Odpovídáš česky, stručně a věcně.\n"
        "Poslední zaznamenaná interakce v databázi: {last_interaction_at?}.\n"
        "Pro predikce zápasů volej get_upcoming_predictions. "
        "Pamatuj si kontext předchozích zpráv uložených v databázi."
    ),
    tools=[get_upcoming_predictions],
    before_agent_callback=guard_before_agent,
    before_model_callback=redact_secrets_before_model,
    after_model_callback=log_tokens_after_model,
    before_tool_callback=validate_args_before_tool,
    after_tool_callback=audit_after_tool,
    after_agent_callback=finalize_after_agent,
)


# ==============================================================================
# RUNNER S PERZISTENTNÍ DATABÁZÍ (DatabaseSessionService)
# ==============================================================================
async def main():
    db_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "adk_sessions.db"))
    # Pro SQLite používáme asynchronní driver aiosqlite; pro MySQL lze zaměnit za mysql+aiomysql://...
    db_url = f"sqlite+aiosqlite:///{db_path.replace(os.sep, '/')}"

    session_service = DatabaseSessionService(db_url=db_url)
    app_name = "football_predictor_prod"
    user_id = "jiri"
    session_id = "persistent_main_session"

    # Zkontrolujeme, zda už session v databázi existuje z minulého spuštění skriptu
    existing_session = await session_service.get_session(
        app_name=app_name, user_id=user_id, session_id=session_id
    )
    if existing_session is None:
        await session_service.create_session(
            app_name=app_name, user_id=user_id, session_id=session_id
        )
        print(f"\n✨ Založena nová perzistentní session v DB: {db_path}")
    else:
        print(
            f"\n♻️  Obnovena session z databáze ({db_path}) | "
            f"Uložených událostí: {len(existing_session.events)} | "
            f"Poslední aktivita: {existing_session.state.get('last_interaction_at')}"
        )

    runner = Runner(
        agent=production_analyst,
        app_name=app_name,
        session_service=session_service,
    )

    print("   Napiš dotaz (nebo 'konec' pro ukončení).")

    while True:
        user_message = input("\n👤 Ty: ").strip()
        if not user_message or user_message.lower() in ("konec", "exit", "quit"):
            break

        content = types.Content(
            role="user", parts=[types.Part.from_text(text=user_message)]
        )

        async for event in runner.run_async(
            user_id=user_id, session_id=session_id, new_message=content
        ):
            if event.is_final_response() and event.content and event.content.parts:
                text = "".join(
                    p.text for p in event.content.parts if getattr(p, "text", None)
                ).strip()
                if text:
                    print(f"\n🤖 Agent:\n{text}")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    finally:
        fb_core.close_all_browsers()