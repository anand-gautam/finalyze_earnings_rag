import json
from typing import Optional, Type, Union

from deepeval.models import DeepEvalBaseLLM
from groq import AsyncGroq, Groq
from pydantic import BaseModel


class GroqJudgeModel(DeepEvalBaseLLM):
    def __init__(self, model_name: str, api_key: str):
        if model_name.startswith("groq/"):
            model_name = model_name[len("groq/"):]

        self.model_name = model_name
        self._client = Groq(api_key=api_key)
        self._async_client = AsyncGroq(api_key=api_key)

    def load_model(self):
        return self._client

    @staticmethod
    def _messages(prompt: str, schema: Optional[Type[BaseModel]]):
        messages = [{"role": "user", "content": prompt}]
        if schema is not None:
            schema_json = json.dumps(schema.model_json_schema())
            messages.insert(
                0,
                {
                    "role": "system",
                    "content": (
                        "Return only a JSON object that conforms to this JSON Schema. "
                        "Do not include Markdown or explanatory text.\n"
                        f"JSON Schema:\n{schema_json}"
                    ),
                },
            )
        return messages

    @staticmethod
    def _parse_response(content: str, schema: Optional[Type[BaseModel]]):
        if schema is None:
            return content
        try:
            return schema.model_validate_json(content)
        except Exception as exc:
            raise ValueError(
                f"Groq returned JSON that does not match {schema.__name__}: {exc}"
            ) from exc

    def generate(
        self,
        prompt: str,
        schema: Optional[Type[BaseModel]] = None,
    ) -> Union[str, BaseModel]:
        response = self._client.chat.completions.create(
            model=self.model_name,
            messages=self._messages(prompt, schema),
            temperature=0,
            response_format={"type": "json_object"} if schema is not None else None,
        )
        content = response.choices[0].message.content
        if content is None:
            raise ValueError("Groq returned an empty response for the judge.")
        return self._parse_response(content, schema)

    async def a_generate(
        self,
        prompt: str,
        schema: Optional[Type[BaseModel]] = None,
    ) -> Union[str, BaseModel]:
        response = await self._async_client.chat.completions.create(
            model=self.model_name,
            messages=self._messages(prompt, schema),
            temperature=0,
            response_format={"type": "json_object"} if schema is not None else None,
        )
        content = response.choices[0].message.content
        if content is None:
            raise ValueError("Groq returned an empty response for the judge.")
        return self._parse_response(content, schema)

    def get_model_name(self) -> str:
        return self.model_name
