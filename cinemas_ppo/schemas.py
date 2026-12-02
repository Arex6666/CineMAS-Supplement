"""Typed inter-agent artifacts and director assessments."""

from typing import Annotated, Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator


Score = Annotated[float, Field(ge=1., le=5.)]


class Artifact(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Character(Artifact):
    character_id: str
    name: str
    motivation: str
    arc: str


class Dialogue(Artifact):
    character_id: str
    line: str


class Scene(Artifact):
    scene_id: str
    act: Literal[1, 2, 3]
    location: str
    action: str
    character_ids: list[str]
    dialogue: list[Dialogue]


class Script(Artifact):
    title: str
    synopsis: str
    characters: list[Character]
    scenes: list[Scene]

    @model_validator(mode="after")
    def check_references(self):
        character_ids = [item.character_id for item in self.characters]
        scene_ids = [item.scene_id for item in self.scenes]
        if not character_ids or not scene_ids or len(set(character_ids)) != len(character_ids) or len(set(scene_ids)) != len(scene_ids):
            raise ValueError("Use nonempty characters/scenes with unique IDs")
        acts = [scene.act for scene in self.scenes]
        if acts != sorted(acts) or set(acts) != {1, 2, 3}:
            raise ValueError("Include acts 1, 2, and 3 in narrative order")
        for scene in self.scenes:
            if not set(scene.character_ids) <= set(character_ids):
                raise ValueError("Scene references an unknown character")
            if any(line.character_id not in scene.character_ids for line in scene.dialogue):
                raise ValueError("Dialogue speakers must appear in their scene")
        return self


class CharacterDesign(Artifact):
    character_id: str
    appearance: str
    costume: str
    visual_style: str
    emotion: str


class CharacterDesigns(Artifact):
    designs: list[CharacterDesign]


class Shot(Artifact):
    shot_id: str
    scene_id: str
    character_ids: list[str]
    composition: str
    camera: str
    action: str
    continuity: str


class Storyboard(Artifact):
    shots: list[Shot]


class ShotPrompt(Artifact):
    shot_id: str
    prompt: str
    negative_prompt: str
    lighting: str
    transition: str


class Cinematography(Artifact):
    shots: list[ShotPrompt]


class DirectorAssessment(Artifact):
    assessment_scope: Literal["production_plan"]
    story_structure: Score
    character_development: Score
    thematic_expression: Score
    dialogue_quality: Score
    temporal_consistency: Score
    text_video_alignment: Score
    format_score: Score
    style_score: Score
    content_score: Score
    feedback: list[str]

    def quality_scores(self) -> list[float]:
        from .interfaces import QUALITY_DIMENSIONS
        return [getattr(self, name) for name in QUALITY_DIMENSIONS]


class Production(Artifact):
    script: Script
    characters: CharacterDesigns
    storyboard: Storyboard
    cinematography: Cinematography


def validate_links(artifact: Artifact, script: Script, storyboard: Storyboard | None = None) -> None:
    """Enforce entity identity and scene/shot order across generated artifacts."""
    characters = {item.character_id for item in script.characters}
    scene_order = {scene.scene_id: index for index, scene in enumerate(script.scenes)}
    if isinstance(artifact, CharacterDesigns):
        identifiers = [item.character_id for item in artifact.designs]
        if len(identifiers) != len(set(identifiers)) or set(identifiers) != characters:
            raise ValueError("Character designs must match script character IDs exactly")
    elif isinstance(artifact, Storyboard):
        identifiers = [shot.shot_id for shot in artifact.shots]
        if not identifiers or len(identifiers) != len(set(identifiers)):
            raise ValueError("Storyboard requires unique shot IDs")
        if {shot.scene_id for shot in artifact.shots} != set(scene_order):
            raise ValueError("Storyboard must cover each script scene")
        order = [scene_order[shot.scene_id] for shot in artifact.shots]
        if order != sorted(order):
            raise ValueError("Storyboard must preserve script scene order")
        scene_characters = {scene.scene_id: set(scene.character_ids) for scene in script.scenes}
        if any(not set(shot.character_ids) <= scene_characters[shot.scene_id] for shot in artifact.shots):
            raise ValueError("Shot characters must belong to the referenced scene")
    elif isinstance(artifact, Cinematography):
        if storyboard is None or [item.shot_id for item in artifact.shots] != [item.shot_id for item in storyboard.shots]:
            raise ValueError("Cinematography must preserve storyboard shot IDs and order")
