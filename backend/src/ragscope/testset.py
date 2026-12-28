from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, model_validator


class EvalCase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    question: str = Field(min_length=1)
    expected_answer: str = Field(min_length=1)
    # Sentences copied from the documents. Empty when the documents have no answer.
    ground_truth_context: list[str] = Field(default_factory=list)
    category: str = "general"


class EvalSet(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    test_cases: list[EvalCase] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique_ids(self):
        ids = [c.id for c in self.test_cases]
        if len(set(ids)) != len(ids):
            raise ValueError("two test cases have the same id")
        return self


def load_test_set(path: str | Path) -> EvalSet:
    return EvalSet.model_validate_json(Path(path).read_text(encoding="utf-8"))
