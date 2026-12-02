"""
LLM provider factory for the Browser AI Agent web UI.

Groq uses the OpenAI-compatible LangChain client, but MUST use Groq's
endpoint and GROQ_API_KEY. It does not require an OpenAI or xAI API key.
"""

import os
from typing import Any, Optional

from openai import OpenAI
from openai.types.chat import (
    ChatCompletionAssistantMessageParam,
    ChatCompletionMessageParam,
    ChatCompletionSystemMessageParam,
    ChatCompletionUserMessageParam,
)
from pydantic import SecretStr

from langchain_core.language_models.base import (
    BaseLanguageModel,
    LanguageModelInput,
)
from langchain_core.messages import AIMessage, BaseMessage, SystemMessage
from langchain_core.prompt_values import PromptValue
from langchain_core.runnables import RunnableConfig
from langchain_anthropic import ChatAnthropic
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_ibm import ChatWatsonx
from langchain_mistralai import ChatMistralAI
from langchain_ollama import ChatOllama
from langchain_openai import AzureChatOpenAI, ChatOpenAI

from . import config


def _get_api_key(provider: str, kwargs: dict[str, Any]) -> str:
    """Get a provider API key from UI arguments or environment."""
    key = kwargs.get("api_key") or os.getenv(f"{provider.upper()}_API_KEY")
    if not key and provider not in {"ollama", "bedrock"}:
        display = config.PROVIDER_DISPLAY_NAMES.get(provider, provider.upper())
        raise ValueError(
            f"{display} API key not found. Set {provider.upper()}_API_KEY "
            "or enter the key in the Web UI."
        )
    return key or ""


def _get_base_url(
    kwargs: dict[str, Any],
    env_name: str,
    default: str = "",
) -> str:
    """Prefer an explicitly supplied UI URL, then environment, then default."""
    return kwargs.get("base_url") or os.getenv(env_name, default)


class DeepSeekR1ChatOpenAI(ChatOpenAI):
    """Compatibility wrapper for DeepSeek reasoner responses."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        raw_key = kwargs.get("api_key")
        client_key = (
            raw_key.get_secret_value()
            if isinstance(raw_key, SecretStr)
            else raw_key
        )
        self._deepseek_client = OpenAI(
            base_url=kwargs.get("base_url"),
            api_key=client_key,
        )

    def _convert_input_messages(
        self, input: LanguageModelInput
    ) -> list[ChatCompletionMessageParam]:
        if isinstance(input, PromptValue):
            raw_items: list[Any] = list(input.to_messages())
        elif isinstance(input, str):
            return [ChatCompletionUserMessageParam(role="user", content=input)]
        else:
            raw_items = list(input)

        messages: list[ChatCompletionMessageParam] = []
        for item in raw_items:
            if isinstance(item, SystemMessage):
                role = "system"
                content = item.content
            elif isinstance(item, AIMessage):
                role = "assistant"
                content = item.content
            elif isinstance(item, BaseMessage):
                role = "user"
                content = item.content
            elif isinstance(item, tuple) and len(item) >= 2:
                role = str(item[0])
                content = item[1]
            else:
                role = "user"
                content = item

            if not isinstance(content, str):
                content = str(content)

            if role == "system":
                messages.append(ChatCompletionSystemMessageParam(role="system", content=content))
            elif role == "assistant":
                messages.append(ChatCompletionAssistantMessageParam(role="assistant", content=content))
            else:
                messages.append(ChatCompletionUserMessageParam(role="user", content=content))
        return messages

    def invoke(
        self,
        input: LanguageModelInput,
        config: Optional[RunnableConfig] = None,
        *,
        stop: Optional[list[str]] = None,
        **kwargs: Any,
    ) -> AIMessage:
        response = self._deepseek_client.chat.completions.create(
            model=self.model_name,
            messages=self._convert_input_messages(input),
        )
        message = response.choices[0].message
        return AIMessage(
            content=message.content or "",
            additional_kwargs={
                "reasoning_content": getattr(message, "reasoning_content", "")
            },
        )

    async def ainvoke(
        self,
        input: LanguageModelInput,
        config: Optional[RunnableConfig] = None,
        *,
        stop: Optional[list[str]] = None,
        **kwargs: Any,
    ) -> AIMessage:
        # Use the synchronous compatibility path in a worker thread.
        import asyncio
        return await asyncio.to_thread(self.invoke, input, config, stop=stop, **kwargs)


class DeepSeekR1ChatOllama(ChatOllama):
    """Extract reasoning and final answer from DeepSeek-R1 Ollama output."""

    @staticmethod
    def _split_response(message: BaseMessage) -> AIMessage:
        text = message.content if isinstance(message.content, str) else str(message.content)
        if "</think>" not in text:
            return message if isinstance(message, AIMessage) else AIMessage(content=text)
        reasoning, answer = text.split("</think>", 1)
        reasoning = reasoning.replace("<think>", "").strip()
        answer = answer.strip()
        if "**JSON Response:**" in answer:
            answer = answer.split("**JSON Response:**", 1)[-1].strip()
        return AIMessage(
            content=answer,
            additional_kwargs={"reasoning_content": reasoning},
        )

    def invoke(
        self,
        input: LanguageModelInput,
        config: Optional[RunnableConfig] = None,
        *,
        stop: Optional[list[str]] = None,
        **kwargs: Any,
    ) -> AIMessage:
        return self._split_response(super().invoke(input, config=config, stop=stop, **kwargs))

    async def ainvoke(
        self,
        input: LanguageModelInput,
        config: Optional[RunnableConfig] = None,
        *,
        stop: Optional[list[str]] = None,
        **kwargs: Any,
    ) -> AIMessage:
        message = await super().ainvoke(input, config=config, stop=stop, **kwargs)
        return self._split_response(message)


def get_llm_model(provider: str, **kwargs: Any) -> BaseLanguageModel:
    """
    Build the LangChain chat model for the selected provider.

    Expected kwargs include model_name, temperature, api_key, base_url,
    num_ctx, num_predict, and api_version where applicable.
    """
    provider = provider.lower().strip()
    api_key = _get_api_key(provider, kwargs)
    secret_api_key = SecretStr(api_key) if api_key else None
    model_name = kwargs.get("model_name")
    temperature = kwargs.get("temperature", 0.0)

    if provider == "anthropic":
        return ChatAnthropic(
            model_name=model_name or "claude-3-5-sonnet-20241022",
            temperature=temperature,
            base_url=_get_base_url(kwargs, "ANTHROPIC_ENDPOINT", "https://api.anthropic.com"),
            api_key=secret_api_key,
        )

    if provider == "mistral":
        return ChatMistralAI(
            model_name=model_name or "mistral-large-latest",
            temperature=temperature,
            base_url=_get_base_url(kwargs, "MISTRAL_ENDPOINT", "https://api.mistral.ai/v1"),
            api_key=secret_api_key,
        )

    if provider == "openai":
        return ChatOpenAI(
            model=model_name or "gpt-4o",
            temperature=temperature,
            base_url=_get_base_url(kwargs, "OPENAI_ENDPOINT", "https://api.openai.com/v1"),
            api_key=secret_api_key,
        )

    if provider == "groq":
        # Groq is OpenAI-compatible, so ChatOpenAI is the client class.
        # The endpoint and key below ensure requests go to Groq, not xAI/OpenAI.
        return ChatOpenAI(
            model=model_name or "openai/gpt-oss-20b",
            temperature=temperature,
            base_url=_get_base_url(
                kwargs,
                "GROQ_ENDPOINT",
                "https://api.groq.com/openai/v1",
            ),
            api_key=secret_api_key,
        )

    if provider == "deepseek":
        base_url = _get_base_url(kwargs, "DEEPSEEK_ENDPOINT", "https://api.deepseek.com")
        selected_model = model_name or "deepseek-chat"
        if selected_model == "deepseek-reasoner":
            return DeepSeekR1ChatOpenAI(
                model=selected_model,
                temperature=temperature,
                base_url=base_url,
                api_key=secret_api_key,
            )
        return ChatOpenAI(
            model=selected_model,
            temperature=temperature,
            base_url=base_url,
            api_key=secret_api_key,
        )

    if provider == "google":
        return ChatGoogleGenerativeAI(
            model=model_name or "gemini-2.0-flash",
            temperature=temperature,
            google_api_key=secret_api_key,
        )

    if provider == "ollama":
        base_url = _get_base_url(kwargs, "OLLAMA_ENDPOINT", "http://localhost:11434")
        selected_model = model_name or "qwen2.5:7b"
        if "deepseek-r1" in selected_model:
            return DeepSeekR1ChatOllama(
                model=selected_model,
                temperature=temperature,
                num_ctx=kwargs.get("num_ctx", 32000),
                num_predict=kwargs.get("num_predict", 1024),
                base_url=base_url,
            )
        return ChatOllama(
            model=selected_model,
            temperature=temperature,
            num_ctx=kwargs.get("num_ctx", 32000),
            num_predict=kwargs.get("num_predict", 1024),
            base_url=base_url,
        )

    if provider == "azure_openai":
        return AzureChatOpenAI(
            model=model_name or "gpt-4o",
            temperature=temperature,
            api_version=kwargs.get("api_version")
            or os.getenv("AZURE_OPENAI_API_VERSION", "2025-01-01-preview"),
            azure_endpoint=_get_base_url(kwargs, "AZURE_OPENAI_ENDPOINT"),
            api_key=secret_api_key,
        )

    if provider == "alibaba":
        return ChatOpenAI(
            model=model_name or "qwen-plus",
            temperature=temperature,
            base_url=_get_base_url(
                kwargs,
                "ALIBABA_ENDPOINT",
                "https://dashscope.aliyuncs.com/compatible-mode/v1",
            ),
            api_key=secret_api_key,
        )

    if provider == "ibm":
        ibm_url = _get_base_url(kwargs, "IBM_ENDPOINT", "https://us-south.ml.cloud.ibm.com")
        ibm_key = os.getenv("IBM_API_KEY") or api_key
        return ChatWatsonx(
            model_id=model_name or "ibm/granite-vision-3.1-2b-preview",
            url=SecretStr(ibm_url),
            project_id=os.getenv("IBM_PROJECT_ID"),
            apikey=SecretStr(ibm_key) if ibm_key else None,
            params={
                "temperature": temperature,
                "max_tokens": kwargs.get("num_ctx", 32000),
            },
        )

    if provider == "moonshot":
        return ChatOpenAI(
            model=model_name or "moonshot-v1-32k-vision-preview",
            temperature=temperature,
            base_url=_get_base_url(kwargs, "MOONSHOT_ENDPOINT"),
            api_key=secret_api_key,
        )

    if provider == "unbound":
        return ChatOpenAI(
            model=model_name or "gpt-4o-mini",
            temperature=temperature,
            base_url=_get_base_url(kwargs, "UNBOUND_ENDPOINT", "https://api.getunbound.ai"),
            api_key=secret_api_key,
        )

    if provider == "siliconflow":
        return ChatOpenAI(
            model=model_name or "Qwen/QwQ-32B",
            temperature=temperature,
            base_url=_get_base_url(kwargs, "SILICONFLOW_ENDPOINT"),
            api_key=secret_api_key,
        )

    if provider == "modelscope":
        return ChatOpenAI(
            model=model_name or "Qwen/QwQ-32B",
            temperature=temperature,
            base_url=_get_base_url(kwargs, "MODELSCOPE_ENDPOINT"),
            api_key=secret_api_key,
            extra_body={"enable_thinking": False},
        )

    raise ValueError(f"Unsupported provider: {provider}")
