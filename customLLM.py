from crewai import BaseLLM
from typing import Any, Dict, List, Optional, Union
import requests
import json

class BedrockProxyLLM(BaseLLM):
    def __init__(self, model: str, endpoint: str, api_key: str, temperature: Optional[float] = None):
        super().__init__(model=model, temperature=temperature)
        self.endpoint = endpoint
        self.api_key = api_key

    # --- função auxiliar para chamar sua API ---
    def _make_api_call(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        #print(self.endpoint)
        resp = requests.post(
            self.endpoint,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json"
            },
            json=payload,
            timeout=600
        )
        resp.raise_for_status()
        return resp.json()

    def call(
        self,
        messages: Union[str, List[Dict[str, str]]],
        tools: Optional[List[dict]] = None,
        callbacks: Optional[List[Any]] = None,
        available_functions: Optional[Dict[str, Any]] = None,
    ) -> Union[str, Any]:
        
        # 1) Normalizar mensagens
        if isinstance(messages, str):
            messages = [{"role": "user", "content": messages}]

        # 2) Montar payload que vai para SUA API
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
        }

        # 3) Passar tools para a API (se for função-calling)
        if tools and self.supports_function_calling():
            payload["tools"] = tools

        # 4) Chamar sua API 
        response = self._make_api_call(payload)
        message = response["choices"][0]["message"]   # padrão OpenAI-like

        # 5) Se houve tool_calls e você tem available_functions, executa as tools
        if "tool_calls" in message and available_functions:
            return self._handle_function_calls(
                message["tool_calls"], messages, tools, available_functions
            )

        # 6) Caso contrário, só devolve o texto
        return message.get("content", "")

    def _handle_function_calls(
        self,
        tool_calls: List[Dict[str, Any]],
        messages: List[Dict[str, Any]],
        tools: Optional[List[dict]],
        available_functions: Dict[str, Any],
    ) -> str:
        """Executa as funções Python e faz a segunda chamada ao LLM."""

        for tool_call in tool_calls:
            print(f"CHAMOU A TOOL {tool_call}")
            fn_name = tool_call["function"]["name"]

            if fn_name not in available_functions:
                continue

            # arguments vem como string JSON
            raw_args = tool_call["function"].get("arguments") or "{}"
            fn_args = json.loads(raw_args)

            result = available_functions[fn_name](**fn_args)

            # Adiciona chamada de tool e resposta no histórico
            messages.append({
                "role": "assistant",
                "content": None,
                "tool_calls": [tool_call],
            })
            messages.append({
                "role": "tool",
                "tool_call_id": tool_call["id"],
                "name": fn_name,
                "content": str(result),
            })

        # Depois de executar as tools, chama o LLM de novo para montar a resposta final
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
        }
        
        if tools and self.supports_function_calling():
            payload["tools"] = tools
        print(f"payload: {payload}")   
        response = self._make_api_call(payload)
        print(f"response: {response}")
        final_message = response["choices"][0]["message"]
        return final_message.get("content", "")

    # Diz pro CrewAI que seu modelo suporta tools
    def supports_function_calling(self) -> bool:
        return True

    def get_context_window_size(self) -> int:
        return 8192
