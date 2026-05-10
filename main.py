import os
from dotenv import load_dotenv
load_dotenv()

from deepeval import login
login(api_key=os.getenv("CONFIDENT_API_KEY"))

import nest_asyncio
nest_asyncio.apply()

from groq import Groq
from deepeval.models.base_model import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase
from deepeval.metrics import AnswerRelevancyMetric
from deepeval import evaluate
from deepeval.evaluate.configs import AsyncConfig

class GroqModel(DeepEvalBaseLLM):
    def __init__(self, api_key: str, model: str = "llama-3.1-8b-instant"):
        self.client = Groq(api_key=api_key)
        self.model = model

    def load_model(self):
        return self.client

    def generate(self, prompt: str) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}]
        )
        return response.choices[0].message.content

    async def a_generate(self, prompt: str) -> str:
        return self.generate(prompt)

    def get_model_name(self):
        return self.model


model = GroqModel(
    api_key=os.getenv("GROQ_API_KEY"),  # ← from .env
    model="llama-3.3-70b-versatile"
)


answer_relevancy_metrics = AnswerRelevancyMetric(
    model=model,
    async_mode=False,
    include_reason=False
)

test_case = LLMTestCase(
    input="Who is the current President of United States?",
    actual_output="Biden",
    retrieval_context=["Joe Biden serves as the current President of America"]
)

evaluate(test_cases=[test_case], 
         metrics=[answer_relevancy_metrics], 
         async_config=AsyncConfig(run_async=False))

# answer_relevancy_metrics.measure(test_case)
# print(answer_relevancy_metrics.score)
