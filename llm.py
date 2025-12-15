from crewai import LLM as cllm
from functions.customLLM import BedrockProxyLLM 

class LLM:
    def __init__(self, logger, fornecedor, MODEL, REGIAO, TEMPERATURE=0):
        self.MODEL = MODEL
        self.TEMPERATURE = TEMPERATURE
        self.REGIAO = REGIAO

        if fornecedor == 'azure':
            self.llm = cllm(
                model="azure/" + MODEL,
                temperature=TEMPERATURE,
                api_base=self.REGIAO.ENDPOINT,
                api_version=self.REGIAO.API_VERSION,
                api_key=self.REGIAO.API_KEY
            )

        elif fornecedor == 'proxy_api_bedrock':  
                self.llm = BedrockProxyLLM(
                    model=MODEL,
                    endpoint=self.REGIAO.ENDPOINT[0],
                    api_key=self.REGIAO.API_KEY,
                    temperature=TEMPERATURE
            )

        else:
            # Fallback (AWS padrão da CrewAI)
            self.llm = cllm(
                model=MODEL,
                aws_region_name=REGIAO,
                temperature=TEMPERATURE
            )
        
        if logger:
            logger.print_log(f'{MODEL} instanciado com sucesso via {fornecedor}.', 'system')