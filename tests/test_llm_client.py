import pytest
from unittest.mock import Mock

from app.generation.llm_client import LLMClient


@pytest.fixture
def fake_client():
    client = Mock()

    response = Mock()
    response.text = "Machine learning is a branch of AI."

    client.models.generate_content.return_value = response

    return client


@pytest.fixture
def llm(fake_client):
    return LLMClient(
        model="test-model",
        client=fake_client
    )


@pytest.fixture
def prompt():
    return {
        "system": "Answer using the provided context.",
        "user": "What is machine learning?"
    }


def test_generate_answer(llm, prompt):
    result = llm.generate(prompt)

    assert result == "Machine learning is a branch of AI."


def test_api_called_correctly(llm, fake_client, prompt):
    llm.generate(prompt)

    fake_client.models.generate_content.assert_called_once_with(
        model="test-model",
        contents=prompt["user"],
        config={
            "system_instruction": prompt["system"]
        }
    )


def test_invalid_prompt(llm):
    with pytest.raises(ValueError):
        llm.generate("invalid")


def test_empty_system_prompt(llm):
    with pytest.raises(ValueError):
        llm.generate({
            "system": "",
            "user": "What is AI?"
        })


def test_empty_user_prompt(llm):
    with pytest.raises(ValueError):
        llm.generate({
            "system": "Answer the question.",
            "user": ""
        })


def test_empty_response(llm, fake_client, prompt):
    fake_client.models.generate_content.return_value.text = ""

    with pytest.raises(RuntimeError):
        llm.generate(prompt)