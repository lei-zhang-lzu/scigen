from __future__ import annotations

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from api.schemas import (
    CifResponse,
    GenerateRequest,
    GenerateResponse,
    HealthResponse,
    JobStatusResponse,
    ScTypeItem,
    SpeciesResponse,
    ScreenRequest,
    ScreenResponse,
    StructureItem,
    StructuresResponse,
)
from api.service import ScigenService, _SC_ROOT

service = ScigenService()


@asynccontextmanager
async def lifespan(app: FastAPI):
    os.chdir(_SC_ROOT)
    yield


app = FastAPI(
    title="SCIGEN API",
    description="结构约束材料生成后端，供微信小程序等客户端调用",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=os.environ.get("SCIGEN_CORS", "*").split(","),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health", response_model=HealthResponse)
def health():
    return HealthResponse(
        status="ok",
        scigen_root=str(service.scigen_root),
        model_path=str(service.model_path),
        gpu_available=service.gpu_available(),
    )


@app.get("/api/sc-types", response_model=list[ScTypeItem])
def sc_types():
    return [ScTypeItem(**item) for item in service.list_sc_types()]


@app.get("/api/species", response_model=SpeciesResponse)
def species():
    keys = service.list_known_species()
    return SpeciesResponse(species=keys, count=len(keys))


@app.post("/api/generate", response_model=GenerateResponse)
def generate(body: GenerateRequest):
    try:
        job = service.start_generate(
            sc=body.sc,
            known_species=body.known_species,
            num_materials=body.num_materials,
            frac_z=body.frac_z,
            composition=body.composition,
            pin_atom_types=body.pin_atom_types,
            bond_species=body.bond_species,
            natm_range=body.natm_range,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e)) from e
    return GenerateResponse(job_id=job.job_id, label=job.label, status=job.status)


@app.post("/api/screen", response_model=ScreenResponse)
def screen(body: ScreenRequest):
    try:
        job = service.start_screen(
            source_job_id=body.job_id,
            screen_mag=body.screen_mag,
            screen_thermo=body.screen_thermo,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e)) from e
    return ScreenResponse(
        job_id=job.job_id,
        label=job.label,
        source_job_id=job.source_job_id or body.job_id,
        status=job.status,
    )


@app.get("/api/jobs/{job_id}", response_model=JobStatusResponse)
def job_status(job_id: str):
    try:
        job = service.get_job(job_id)
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    num = service._count_cifs(job.cif_dir) if job.cif_dir else 0
    return JobStatusResponse(
        job_id=job.job_id,
        label=job.label,
        status=job.status,
        kind=job.kind,
        error=job.error,
        num_structures=num,
        run_time_sec=job.run_time_sec,
        source_job_id=job.source_job_id,
    )


@app.get("/api/jobs/{job_id}/structures", response_model=StructuresResponse)
def job_structures(job_id: str):
    try:
        job = service.get_job(job_id)
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    if job.status != "done":
        raise HTTPException(status_code=400, detail="任务尚未完成")
    structs = [StructureItem(**s) for s in service.list_structures(job_id)]
    return StructuresResponse(job_id=job_id, label=job.label, structures=structs)


@app.get("/api/jobs/{job_id}/structures/{index}/cif", response_model=CifResponse)
def job_cif(job_id: str, index: int):
    try:
        filename, content = service.read_cif(job_id, index)
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except (RuntimeError, IndexError) as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    return CifResponse(
        job_id=job_id,
        index=index,
        filename=filename,
        cif_content=content,
    )
