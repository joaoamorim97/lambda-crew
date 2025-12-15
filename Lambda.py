## lambda_bedrock_converse.py
import boto3
import os
import json
from typing import List, Dict, Any, Optional

# ============ CONFIGURAÇÕES DE LOG/S3 (ADICIONADO) ============

ENABLE_S3_LOGS = True
S3_BUCKET = "logs-test-jude"


def save_log_s3(log_data, file_name=None):
    """Salva logs no S3 sem alterar o fluxo do Lambda."""
    if not ENABLE_S3_LOGS:
        return

    s3 = boto3.client("s3")
    import uuid, json

    if not file_name:
        file_name = str(uuid.uuid4()) + ".json"

    s3.put_object(
        Bucket=S3_BUCKET,
        Key=f"logs/{file_name}",
        Body=json.dumps(log_data, ensure_ascii=False, default=str),
        ContentType="application/json"
    )


# --- cliente bedrock-runtime ---
BEDROCK_REGION = os.getenv("AWS_REGION", "us-east-1")
bedrock = boto3.client("bedrock-runtime", region_name=BEDROCK_REGION)


# ============ RETRY ADICIONADO ============
def call_bedrock_with_retry(
    converse_kwargs,
    timeout_seconds=850,
    context=None
):
    """
    Nova lógica de retry:
    - Primeiro retry após 5 segundos
    - Próximos retries sempre no primeiro segundo do minuto seguinte
    """
    import time
    import uuid
    from datetime import datetime, timedelta
    from zoneinfo import ZoneInfo

    start = time.time()
    attempt = 0

    # === ID QUE SE REPETE PARA TODA A CHAMADA BEDROCK ===
    bedrock_call_id = str(uuid.uuid4())

    while True:
        attempt += 1

        now = datetime.now(ZoneInfo("America/Sao_Paulo"))
        timestamp_fmt = now.strftime("%Y_%m_%d_%H_%M_%S_%f")

        try:
            print(f"[Retry] Tentativa {attempt} chamando Bedrock...")
            print(f"[Retry] kwargs {converse_kwargs} chamando Bedrock...")
            resp = bedrock.converse(**converse_kwargs)
            print(f"[Retry] resp {resp} chamando Bedrock...")
            # ==== LOG SUCESSO ====
            log_name = f"{global_event_id}_{timestamp_fmt}_{bedrock_call_id}_sucesso.json"

            save_log_s3(
                {
                "event_id": global_event_id,
                "bedrock_call_id": bedrock_call_id,
                "request_id": str(uuid.uuid4()),
                "timestamp": int(time.time()),
                "date": datetime.now(ZoneInfo("America/Sao_Paulo")).isoformat(),
                "model": converse_kwargs.get("model"),
                "event_body": converse_kwargs,
                "result_preview": resp,
                "lambda_remaining_ms": context.get_remaining_time_in_millis() if context else None,
                "memory_limit_mb": context.memory_limit_in_mb if context else None,
                },
                file_name=log_name
            )

            return resp

        except Exception as e:
            elapsed = time.time() - start

            # ==== LOG RETRY ====
            log_name = f"{global_event_id}_{timestamp_fmt}_{bedrock_call_id}_retry_{attempt}.json"
            save_log_s3(
                {
                    "event_id": global_event_id,
                    "timestamp": timestamp_fmt,
                    "status": "retry",
                    "attempt": attempt,
                    "bedrock_call_id": bedrock_call_id,
                    "error": str(e)
                },
                file_name=log_name
            )

            if elapsed > timeout_seconds:
                print(f"[Retry] Timeout após {elapsed:.2f}s")

                # ==== LOG TIMEOUT ====
                log_name = f"{global_event_id}_{timestamp_fmt}_{bedrock_call_id}_timeout.json"
                save_log_s3(
                    {
                        "event_id": global_event_id,
                        "timestamp": timestamp_fmt,
                        "status": "timeout",
                        "bedrock_call_id": bedrock_call_id,
                        "error": str(e),
                    },
                    file_name=log_name
                )

                raise Exception(f"Timeout de {timeout_seconds}s. Último erro: {str(e)}")

            # ========== NOVA LÓGICA DE ESPERA ==========

            if attempt == 1:
                # 1️⃣ Primeiro retry → esperar 5 segundos
                wait_seconds = 5
            else:
                # 2️⃣ Retries seguintes → primeiro segundo do próximo minuto
                now = datetime.now(ZoneInfo("America/Sao_Paulo"))
                next_minute = (now + timedelta(minutes=1)).replace(second=1, microsecond=0)
                wait_seconds = (next_minute - now).total_seconds()

            print(f"[Retry] Tentativa {attempt} falhou: {e}. Aguardando {wait_seconds:.2f}s...")

            time.sleep(wait_seconds)

# ============ HELPERS COMUNS ============

def _openai_to_bedrock_messages(messages: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Converte messages no formato OpenAI para:
    - system: List[{"text": "..."}]
    - messages: List[{"role": "...", "content": [...] }]
    """
    system_blocks = []
    convo_messages = []

    for m in messages:
        role = m.get("role", "user")
        content = m.get("content")

        # system -> vira 'system' separado
        if role == "system":
            if isinstance(content, str) and content.strip():
                system_blocks.append({"text": content})
            continue

        # user, assistant, tool entram em messages
        if role == "user":
            convo_messages.append(
                {
                    "role": "user",
                    "content": [{"text": content}],
                }
            )

        elif role == "assistant":
            blocks = []
            # pode ter texto + tool_calls (em teoria)
            if content:
                blocks.append({"text": content})

            tool_calls = m.get("tool_calls") or []
            for tc in tool_calls:
                fn = tc["function"]["name"]
                raw_args = tc["function"].get("arguments") or "{}"
                try:
                    args = json.loads(raw_args)
                except Exception:
                    args = {}

                blocks.append(
                    {
                        "toolUse": {
                            "toolUseId": tc.get("id", "tool-call-1"),
                            "name": fn,
                            "input": args,
                        }
                    }
                )

            convo_messages.append(
                {
                    "role": "assistant",
                    "content": blocks or [{"text": ""}],
                }
            )

        elif role == "tool":
            # Mensagem de resultado de tool no padrão OpenAI → toolResult pro Bedrock
            tool_call_id = m.get("tool_call_id") or m.get("id", "tool-call-1")
            result_text = str(content)

            convo_messages.append(
                {
                    "role": "user",
                    "content": [
                        {
                            "toolResult": {
                                "toolUseId": tool_call_id,
                                "content": [{"text": result_text}],
                                "status": "success",
                            }
                        }
                    ],
                }
            )

        else:
            # fallback genérico como user
            convo_messages.append(
                {
                    "role": "user",
                    "content": [{"text": str(content)}],
                }
            )

    return {
        "system": system_blocks if system_blocks else None,
        "messages": convo_messages,
    }


def _openai_tools_to_bedrock_toolconfig(
    tools: Optional[List[Dict[str, Any]]]
) -> Optional[Dict[str, Any]]:
    """
    Converte tools no formato OpenAI para toolConfig.tools do Bedrock
    """
    if not tools:
        return None

    bedrock_tools = []
    for t in tools:
        fn = t.get("function", {})
        name = fn.get("name", "unnamed_tool")
        description = fn.get("description", "")
        parameters = fn.get("parameters", {})

        bedrock_tools.append(
            {
                "toolSpec": {
                    "name": name,
                    "description": description,
                    "inputSchema": {
                        "json": parameters
                    },
                }
            }
        )

    return {"tools": bedrock_tools}


def _bedrock_output_to_openai_message(resp: Dict[str, Any]) -> Dict[str, Any]:
    """
    Converte a resposta do Converse API para um message OpenAI-like:
    {
      "role": "assistant",
      "content": "...",
      "tool_calls": [...]  # opcional
    }
    """
    message = resp["output"]["message"]
    content_blocks = message.get("content", [])

    texts: List[str] = []
    tool_calls: List[Dict[str, Any]] = []

    for block in content_blocks:
        if "text" in block:
            texts.append(block["text"])

        elif "toolUse" in block:
            tu = block["toolUse"]
            tool_calls.append(
                {
                    "id": tu["toolUseId"],
                    "type": "function",
                    "function": {
                        "name": tu["name"],
                        "arguments": json.dumps(
                            tu.get("input") or {}, ensure_ascii=False
                        ),
                    },
                }
            )

    if tool_calls:
        # priorizamos tool_calls (CrewAI vai fazer a segunda chamada)
        return {
            "role": "assistant",
            "content": None,
            "tool_calls": tool_calls,
        }

    # Caso não haja tool_use, devolve só texto
    return {
        "role": "assistant",
        "content": "".join(texts),
        "tool_calls": None,
    }


def _response(status_code: int, body: Any) -> Dict[str, Any]:
    """
    Formata resposta no padrão proxy do API Gateway.
    """
    return {
        "statusCode": status_code,
        "headers": {
            "Content-Type": "application/json",
            "Access-Control-Allow-Origin": "*",  # ajuste se quiser CORS mais restrito
        },
        "body": json.dumps(body, ensure_ascii=False, default=str),
    }



# ============ HANDLER DE NEGÓCIO ============

def _handle_chat_completions(body: Dict[str, Any], context=None) -> Dict[str, Any]:
    """
    Implementa a lógica do antigo POST /v1/chat/completions (FastAPI)
    """

    # ==== LOG: captura início da chamada ====
    from datetime import datetime
    from zoneinfo import ZoneInfo
    import uuid

    global global_event_id
    global_event_id = str(uuid.uuid4())

    now = datetime.now(ZoneInfo("America/Sao_Paulo"))
    timestamp_fmt = now.strftime("%Y_%m_%d_%H_%M_%S_%f")

    # start_log_name = f"{global_event_id}_{timestamp_fmt}_START.json"
    # save_log_s3(
    #     {
    #         "event_id": global_event_id,
    #         "timestamp": timestamp_fmt,
    #         "status": "start",
    #         "body": body,
    #     },
    #     file_name=start_log_name
    # )

    # (resto do código ORIGINAL 100% igual)
    model = body["model"]
    messages = body["messages"]
    tools = body.get("tools")
    temperature = body.get("temperature", 0)
    max_tokens = body.get("max_tokens", 1024)

    converted = _openai_to_bedrock_messages(messages)
    print(f"converted: {converted}")
    system = converted["system"]
    print(f"system: {system}")
    br_messages = converted["messages"]
    print(f"messages: {br_messages}")

    tool_config = _openai_tools_to_bedrock_toolconfig(tools)
    print(f"tool_config: {tool_config}")

    inference_config = {
        "temperature": temperature,
        "maxTokens": max_tokens,
        "stopSequences": ["Observation:"],
    }
    print(f"inference_config: {inference_config}")

    converse_kwargs: Dict[str, Any] = {
        "modelId": model,
        "messages": br_messages,
        "inferenceConfig": inference_config,
    }
    print(f"converse_kwargs inicial: {converse_kwargs}")

    if system:
        converse_kwargs["system"] = system
        print(f"converse_kwargs com system: {converse_kwargs}")

    if tool_config:
        converse_kwargs["toolConfig"] = tool_config
        print(f"converse_kwargs com tool_config: {converse_kwargs}")

    print("confirmando que chamou bedrock")
    resp = call_bedrock_with_retry(converse_kwargs, context=context)
    print(f"resp: {resp}")

    message = _bedrock_output_to_openai_message(resp)
    print(f"message: {message}")

    return {
        "model": model,
        "choices": [
            {
                "message": message
            }
        ],
    }

# ============ LAMBDA HANDLER ============

def lambda_handler(event, context):
    """
    Handler principal do Lambda, chamado pelo API Gateway (REST ou HTTP API com proxy).
    Roteia para:
      - POST /v1/chat/completions
    """
    print(f"event recebido: {json.dumps(event, default=str)}")

    # === DEFINE O EVENT_ID GLOBAL POR REQUISIÇÃO ====
    import uuid
    global global_event_id
    global_event_id = str(uuid.uuid4())


    # Compatível com REST API (v1) e HTTP API (v2)
    method = event.get("httpMethod") or event.get("requestContext", {}).get("http", {}).get("method")
    path = event.get("path") or event.get("rawPath")

    # Body pode vir string
    try:
        body = json.loads(event.get("body") or "{}")
    except Exception as e:
        print(f"Erro ao fazer parse do body: {e}")

        # ===== LOG ERRO S3 (ADICIONADO) =====
        from datetime import datetime
        from zoneinfo import ZoneInfo
        import time, uuid

        error_log = {
            "request_id": str(uuid.uuid4()),
            "timestamp": int(time.time()),
            "date": datetime.now(ZoneInfo("America/Sao_Paulo")).isoformat(),
            "route": "parse_error",
            "error": str(e),
            "event_body": event.get("body"),
        }
        parse_err_name = f"{global_event_id}_{int(time.time())}_parse_error.json"
        save_log_s3(error_log, file_name=parse_err_name)


        return _response(400, {"error": "Invalid JSON body"})

    # --- Rota única: /v1/chat/completions ---
    if method == "POST" and path in ["/v1/chat/completions", "/api-call-teste-logicalis", "/api_call"]:
        try:
            result = _handle_chat_completions(body, context=context)

            # ===== LOG SUCESSO S3 (ADICIONADO) =====
            from datetime import datetime
            from zoneinfo import ZoneInfo
            import time, uuid

            success_log = {
                "request_id": str(uuid.uuid4()),
                "timestamp": int(time.time()),
                "date": datetime.now(ZoneInfo("America/Sao_Paulo")).isoformat(),
                "route": path,
                "model": body.get("model"),
                "event_body": body,
                "result_preview": result,
                "lambda_remaining_ms": context.get_remaining_time_in_millis(),
                "memory_limit_mb": context.memory_limit_in_mb,
            }

            #success_log_name = f"{global_event_id}_{timestamp_fmt}_{bedrock_call_id}_sucesso.json"
            #save_log_s3(success_log, file_name=success_log_name)


            return _response(200, result)

        except Exception as e:
            print(f"Erro em /v1/chat/completions: {e}")

            # ===== LOG ERRO S3 (ADICIONADO) =====
            from datetime import datetime
            from zoneinfo import ZoneInfo
            import time, uuid

            error_log = {
                "request_id": str(uuid.uuid4()),
                "timestamp": int(time.time()),
                "date": datetime.now(ZoneInfo("America/Sao_Paulo")).isoformat(),
                "route": path,
                "model": body.get("model"),
                "error": str(e),
                "event_body": body,
                "lambda_remaining_ms": context.get_remaining_time_in_millis(),
                "memory_limit_mb": context.memory_limit_in_mb,
            }
            # error_log_name = f"{global_event_id}_{int(time.time())}_lambda_erro.json"
            # save_log_s3(error_log, file_name=error_log_name)


            return _response(500, {"error": "Internal server error", "details": str(e)})

    # Se não bateu na rota
    return _response(404, {"error": f"Route not found: {method} {path}"})
