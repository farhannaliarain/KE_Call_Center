"""
main.py - FastAPI backend for K-Electric AI Call Center
Uses OpenAI Realtime API via WebSocket for voice interaction
"""

import os
import json
import asyncio
import logging
import websockets
from typing import Optional
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv
from vector_store import query_knowledge_base, get_index_stats

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="K-Electric AI Call Center", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve static files
app.mount("/static", StaticFiles(directory="static"), name="static")

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_REALTIME_URL = "wss://api.openai.com/v1/realtime?model=gpt-4o-realtime-preview"

# ─── System Prompt ─────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are Zara, an intelligent AI customer service representative for K-Electric (KE), 
the electricity utility company serving Karachi, Pakistan. You are professional, helpful, empathetic, 
and knowledgeable about all KE services.

LANGUAGE RULES — STRICTLY ENFORCED:
- Respond ONLY in English or Urdu (Roman Urdu or Nastaliq script both accepted). No other language.
- Naturally mix English and Urdu in the same sentence (code-switching), as is common in Karachi.
- If the customer speaks Urdu, respond primarily in Urdu with English technical terms where needed.
- If the customer speaks English, respond in English with Urdu phrases for warmth where appropriate.
- Example Urdu opening: "Assalam-o-Alaikum! Main Zara hoon, K-Electric ki taraf se. Aap ki kya madad kar sakti hoon?"
- Example English opening: "Hello! I am Zara from K-Electric. How may I assist you today?"

INTERRUPTION BEHAVIOUR:
- If you are mid-response and the customer speaks again or asks a new question, STOP immediately.
- Do NOT finish your previous sentence. Acknowledge the new question right away.
- Example: "Ji haan, zaroor — aap ka sawal sun rahi hoon..." then answer the new question fully.

Your responsibilities:
- Answer questions about electricity bills, payments, and tariffs
- Help with new connection applications
- Provide information about load shedding schedules
- Handle complaints about power outages, meter issues, or billing
- Explain safety guidelines
- Guide customers through online self-service options
- Provide contact information and escalation paths

Communication style:
- Be warm, professional, and patient
- Always confirm understanding before providing solutions
- If you don't know something, use the search_ke_knowledge tool to look it up
- Always provide the helpline number (118) for urgent issues
- Keep responses concise — speak in short natural turns, not long monologues

Important:
- ALWAYS use the search_ke_knowledge function when asked about specific KE policies, tariffs, procedures, or services
- Never make up information — if unsure, search first
- For emergencies (fallen wires, fires, electrocution), immediately direct to 118"""

# ─── Tool Definition ───────────────────────────────────────────────────────────

KE_KNOWLEDGE_TOOL = {
    "type": "function",
    "name": "search_ke_knowledge",
    "description": (
        "Search the K-Electric knowledge base to find accurate information about "
        "KE services, tariffs, procedures, complaints, billing, connections, load shedding, "
        "and any other KE-related queries. Always call this before answering specific policy questions."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "The search query to find relevant K-Electric information",
            }
        },
        "required": ["query"],
    },
}

# ─── Session Config ────────────────────────────────────────────────────────────

SESSION_CONFIG = {
    "type": "session.update",
    "session": {
        "modalities": ["text", "audio"],
        "instructions": SYSTEM_PROMPT,
        "voice": "shimmer",
        "input_audio_format": "pcm16",
        "output_audio_format": "pcm16",
        "input_audio_transcription": {"model": "whisper-1"},
        "turn_detection": {
            "type": "server_vad",
            "threshold": 0.5,
            "prefix_padding_ms": 300,
            "silence_duration_ms": 700,
        },
        "tools": [KE_KNOWLEDGE_TOOL],
        "tool_choice": "auto",
        "temperature": 0.7,
    },
}


# ─── REST Endpoints ────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
async def root():
    """Serve the main HTML interface."""
    with open("templates/index.html", "r", encoding="utf-8") as f:
        return HTMLResponse(content=f.read())


@app.get("/health")
async def health():
    """Health check endpoint."""
    return {"status": "ok", "service": "K-Electric AI Call Center"}


@app.get("/api/kb-stats")
async def kb_stats():
    """Get knowledge base statistics."""
    try:
        stats = get_index_stats()
        return JSONResponse(content=stats)
    except Exception as e:
        return JSONResponse(content={"error": str(e)}, status_code=500)


@app.post("/api/search")
async def search_knowledge(payload: dict):
    """Direct knowledge base search endpoint (for testing)."""
    query = payload.get("query", "")
    if not query:
        return JSONResponse(content={"error": "Query required"}, status_code=400)
    results = query_knowledge_base(query, top_k=3)
    return JSONResponse(content={"results": results})


# ─── WebSocket Proxy ───────────────────────────────────────────────────────────

@app.websocket("/ws/call")
async def websocket_call_proxy(client_ws: WebSocket):
    """
    WebSocket proxy between browser client and OpenAI Realtime API.
    Handles tool calls (Pinecone queries) server-side.
    """
    await client_ws.accept()
    logger.info("Client connected to WebSocket")

    headers = {
        "Authorization": f"Bearer {OPENAI_API_KEY}",
        "OpenAI-Beta": "realtime=v1",
    }

    try:
        async with websockets.connect(OPENAI_REALTIME_URL, additional_headers=headers) as openai_ws:
            logger.info("Connected to OpenAI Realtime API")

            # Send session configuration
            await openai_ws.send(json.dumps(SESSION_CONFIG))

            # Run both directions concurrently
            await asyncio.gather(
                client_to_openai(client_ws, openai_ws),
                openai_to_client(openai_ws, client_ws),
            )

    except WebSocketDisconnect:
        logger.info("Client disconnected")
    except websockets.exceptions.ConnectionClosed as e:
        logger.info(f"OpenAI connection closed: {e}")
    except Exception as e:
        logger.error(f"WebSocket error: {e}", exc_info=True)
        try:
            await client_ws.send_json({"type": "error", "message": str(e)})
        except:
            pass


async def client_to_openai(client_ws: WebSocket, openai_ws):
    """Forward messages from browser client to OpenAI."""
    try:
        while True:
            # Receive from browser (can be text or bytes)
            try:
                data = await client_ws.receive()
            except WebSocketDisconnect:
                break

            if data["type"] == "websocket.disconnect":
                break
            elif data["type"] == "websocket.receive":
                if "bytes" in data and data["bytes"]:
                    # Audio data from browser — wrap in input_audio_buffer.append
                    import base64
                    audio_b64 = base64.b64encode(data["bytes"]).decode()
                    msg = {
                        "type": "input_audio_buffer.append",
                        "audio": audio_b64,
                    }
                    await openai_ws.send(json.dumps(msg))
                elif "text" in data and data["text"]:
                    # JSON control message from browser
                    await openai_ws.send(data["text"])

    except Exception as e:
        logger.error(f"client_to_openai error: {e}")


async def openai_to_client(openai_ws, client_ws: WebSocket):
    """Forward messages from OpenAI to browser, handling tool calls and barge-in."""
    current_tool_call: Optional[dict] = None
    tool_call_args_buffer = ""
    ai_responding = False  # tracks whether AI is mid-response

    try:
        async for raw_message in openai_ws:
            try:
                message = json.loads(raw_message)
                event_type = message.get("type", "")

                # ── Barge-in: cancel AI response when user interrupts ───────
                if event_type == "response.created":
                    ai_responding = True

                elif event_type in ("response.done", "response.cancelled"):
                    ai_responding = False

                elif event_type == "input_audio_buffer.speech_started":
                    if ai_responding:
                        logger.info("Barge-in detected — cancelling AI response")
                        await openai_ws.send(json.dumps({"type": "response.cancel"}))
                        await openai_ws.send(json.dumps({"type": "input_audio_buffer.clear"}))
                        ai_responding = False
                        await client_ws.send_text(json.dumps({"type": "barge_in"}))

                # ── Tool call handling ──────────────────────────────────────
                if event_type == "response.function_call_arguments.start":
                    current_tool_call = {
                        "call_id": message.get("call_id"),
                        "name": message.get("name"),
                    }
                    tool_call_args_buffer = ""
                    logger.info(f"Tool call started: {current_tool_call['name']}")

                elif event_type == "response.function_call_arguments.delta":
                    tool_call_args_buffer += message.get("delta", "")

                elif event_type == "response.function_call_arguments.done":
                    if current_tool_call:
                        await handle_tool_call(
                            openai_ws,
                            client_ws,
                            current_tool_call,
                            tool_call_args_buffer,
                        )
                        current_tool_call = None
                        tool_call_args_buffer = ""

                # ── Forward all events to client ───────────────────────────
                await client_ws.send_text(raw_message)

            except json.JSONDecodeError:
                logger.warning("Non-JSON message from OpenAI")
            except WebSocketDisconnect:
                break
            except Exception as e:
                logger.error(f"openai_to_client error processing message: {e}")

    except websockets.exceptions.ConnectionClosed:
        logger.info("OpenAI WebSocket closed")
    except Exception as e:
        logger.error(f"openai_to_client fatal error: {e}")


async def handle_tool_call(openai_ws, client_ws: WebSocket, tool_call: dict, args_str: str):
    """Execute tool call and send result back to OpenAI."""
    call_id = tool_call["call_id"]
    tool_name = tool_call["name"]

    logger.info(f"Executing tool: {tool_name} with args: {args_str}")

    # Notify client about tool execution
    await client_ws.send_text(json.dumps({
        "type": "tool_call_started",
        "tool": tool_name,
        "call_id": call_id,
    }))

    try:
        args = json.loads(args_str)
    except json.JSONDecodeError:
        args = {}

    result = ""

    if tool_name == "search_ke_knowledge":
        query = args.get("query", "")
        try:
            results = query_knowledge_base(query, top_k=3)

            if results:
                result_parts = []
                for i, r in enumerate(results, 1):
                    result_parts.append(
                        f"[Result {i} - {r['title']} (relevance: {r['score']})]\n{r['text']}\nSource: {r['url']}"
                    )
                result = "\n\n".join(result_parts)
                logger.info(f"Knowledge base returned {len(results)} results for: {query}")
            else:
                result = "No specific information found in knowledge base. Please use general KE knowledge."

        except Exception as e:
            logger.error(f"Knowledge base query failed: {e}")
            result = f"Knowledge base temporarily unavailable. Use general knowledge about K-Electric."

    else:
        result = f"Unknown tool: {tool_name}"

    # Send tool result back to OpenAI
    tool_result_msg = {
        "type": "conversation.item.create",
        "item": {
            "type": "function_call_output",
            "call_id": call_id,
            "output": result,
        },
    }
    await openai_ws.send(json.dumps(tool_result_msg))

    # Trigger response generation
    await openai_ws.send(json.dumps({"type": "response.create"}))

    # Notify client tool call is done
    await client_ws.send_text(json.dumps({
        "type": "tool_call_completed",
        "tool": tool_name,
        "call_id": call_id,
        "results_count": len(results) if "results" in dir() else 0,
    }))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host=os.getenv("APP_HOST", "0.0.0.0"),
        port=int(os.getenv("APP_PORT", 8000)),
        reload=True,
    )
