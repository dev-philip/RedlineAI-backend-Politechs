# app/routers/ingest.py
# 13s is pretty normal for “save → parse → chunk → embed → write,
import os
import uuid
import shutil
from typing import List, Optional, Dict, Any, Annotated

from fastapi import APIRouter, UploadFile, File, Form, Depends, HTTPException
from starlette.concurrency import run_in_threadpool

from app.config import settings
from app.schemas.ingestion import IngestResponse
from app.services.ingestion_graph import build_ingest_graph

from app.db import get_tidb_session
from app.services.rag_qa import answer_contract_question


from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession


from sqlalchemy.exc import IntegrityError
from app.db import get_db
from app.repositories.user_repo import UserRepository
from app.schemas.user import UserCreate, UserCreateResponse

from app.services.s3_service import S3Service
from app.dependencies import get_s3_service
from app.repositories.contracts_repo import update_contract_file_url_and_user, update_contract_user_id


router = APIRouter(tags=["Ingestion"])

# Where uploaded files are temporarily staged before parsing
INGEST_DIR = "/tmp/redline_ingest"
os.makedirs(INGEST_DIR, exist_ok=True)

# Build the LangGraph once per process
graph = build_ingest_graph()


@router.post(
    "/ingest",
    response_model=List[IngestResponse],
    summary="Ingest new data",
    description="Ingest (PDF parse + chunk + embed + DB). No S3 upload."
)
async def ingest_files(
    files: List[UploadFile] = File(...),
    doc_type: Optional[str] = Form(default=None),
    tenant: Optional[str] = Form(default=None),
    tags: Optional[str] = Form(default=None),

    # auth-ish hints
    is_logged_in: bool = Form(default=False),
    user_id: Optional[int] = Form(default=None),

    # deps
    session: AsyncSession = Depends(get_tidb_session),
):
    results: List[IngestResponse] = []

    for f in files:
        # 1) temp file
        tmp_name = f"{uuid.uuid4()}_{f.filename}"
        tmp_path = os.path.join(INGEST_DIR, tmp_name)
        with open(tmp_path, "wb") as out:
            shutil.copyfileobj(f.file, out)

        # 2) meta
        meta: Dict[str, Any] = {
            "original_filename": f.filename,
            "doc_type": doc_type,
            "tenant": tenant,
            "tags": [t.strip() for t in (tags.split(",") if tags else [])],
        }

        # 3) run ingestion pipeline
        state = {
            "file_path": tmp_path,
            "meta": meta,
            "sha256": "",
            "contract_id": "",
            "docs": [],
            "chunks": [],
            "stored_ids": [],
            "skipped": False,
        }
        final_state = await run_in_threadpool(graph.invoke, state)

        contract_id = final_state.get("contract_id")
        skipped = bool(final_state.get("skipped"))
        sha256 = final_state.get("sha256")

        # 4) ONLY update the contract's user_id (no S3)
        if not skipped and contract_id and is_logged_in and user_id is not None:
            await update_contract_user_id(
                session=session,
                contract_id=contract_id,
                user_id=user_id,
            )

        # 5) build response
        results.append(
            IngestResponse(
                file_name=f.filename,
                contract_id=contract_id,
                sha256=sha256,
                chunks=len(final_state.get("chunks", [])),
                stored_ids=final_state.get("stored_ids", []),
                metadata=meta,  # no file_url included anymore
                skipped=skipped,
            )
        )

        # optional cleanup
        # try: os.remove(tmp_path)
        # except Exception: pass

    return results

class QARequest(BaseModel):
    question: str
    k: int = 6
    mmr: bool = True


@router.post("/contracts/{contract_id}/qa", response_model=dict)
async def contract_qa(contract_id: str, payload: dict):
    # Wrap in lambda so the thread gets zero extra args
    return await run_in_threadpool(lambda: answer_contract_question(contract_id, payload))


@router.post("/users", response_model=UserCreateResponse, status_code=201)
async def create_user(payload: UserCreate, db: AsyncSession = Depends(get_db)):
    repo = UserRepository(db)
    try:
        user = await repo.create(payload)
        await db.commit()
    except IntegrityError:
        await db.rollback()
        # email/google_id are unique; return a helpful error
        raise HTTPException(status_code=409, detail="User with this email or google_id already exists")

    # id is int now — no str() conversion
    return UserCreateResponse(id=user.id, email=user.email, name=user.name)