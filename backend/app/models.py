from typing import List, Optional

from pydantic import BaseModel


class PredictResponse(BaseModel):
    predicted_index: int
    predicted_class: str
    care_tips: Optional[str] = None  # Gemini'den gelen bakım önerileri


class ClassInfo(BaseModel):
    index: int
    name: str


class ClassesResponse(BaseModel):
    classes: List[ClassInfo]

