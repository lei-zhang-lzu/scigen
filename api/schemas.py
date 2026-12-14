from __future__ import annotations

from typing import List, Union

from pydantic import BaseModel, Field, field_validator


class HealthResponse(BaseModel):
    status: str
    scigen_root: str
    model_path: str
    gpu_available: bool


class ScTypeItem(BaseModel):
    id: str
    label: str
    natm_min: int
    natm_max: int


class SpeciesResponse(BaseModel):
    species: list[str]
    count: int


class GenerateRequest(BaseModel):
    sc: str = Field(..., description="结构约束类型，如 kag / hon / tri / sqr")
    known_species: Union[str, List[str]] = Field(
        default="Fe",
        description="约束元素：单个符号，或符号列表；生成时每个结构从列表中随机选一种",
    )
    num_materials: int = Field(2, ge=1, le=20, description="生成结构数量")
    frac_z: float = Field(0.5, ge=0.0, lt=1.0, description="二维几何图案 z 分数")
    composition: str | None = Field(
        None, description="钉住化学式组成；未约束位点按剩余元素（通常为 O）填充"
    )
    pin_atom_types: bool = Field(False, description="扩散时冻结全部原子种类")
    bond_species: str | None = Field(None, description="格子键长从该元素 KDE 采样；氧化物用 O")
    natm_range: list[int] | None = Field(
        None, min_length=2, max_length=2, description="覆盖默认 sc 原子数范围 [min, max]"
    )

    @field_validator("known_species", mode="before")
    @classmethod
    def normalize_known_species(cls, v):
        if v is None or v == "":
            return ["Fe"]
        if isinstance(v, str):
            parts = [
                p.strip()
                for p in v.replace("，", ",").replace("；", ",").replace(";", ",").split(",")
                if p.strip()
            ]
            return parts or ["Fe"]
        if isinstance(v, (list, tuple)):
            parts = [str(x).strip() for x in v if str(x).strip()]
            return parts or ["Fe"]
        raise ValueError("known_species 须为元素符号或符号列表")


class GenerateResponse(BaseModel):
    job_id: str
    label: str
    status: str


class ScreenRequest(BaseModel):
    job_id: str = Field(..., description="已完成的生成任务 job_id")
    screen_mag: bool = False
    screen_thermo: bool = False


class ScreenResponse(BaseModel):
    job_id: str
    label: str
    source_job_id: str
    status: str


class JobStatusResponse(BaseModel):
    job_id: str
    label: str
    status: str
    kind: str = "generate"
    error: str | None = None
    num_structures: int = 0
    run_time_sec: float | None = None
    source_job_id: str | None = None


class StructureItem(BaseModel):
    index: int
    filename: str
    formula: str | None = None
    space_group: str | None = None


class StructuresResponse(BaseModel):
    job_id: str
    label: str
    structures: list[StructureItem]


class CifResponse(BaseModel):
    job_id: str
    index: int
    filename: str
    cif_content: str
