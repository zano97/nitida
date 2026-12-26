"""The assistant: a question or a button goes in, a result written by the program comes out."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request

from ai import assistant, bands, literature
from ai.facts import Screen
from ai.question import About
from ai.reports import FUNCTIONS, cards
from models.schemas import AssistantAskRequest, AssistantRunRequest, AssistantScreen

router = APIRouter()


@router.get("")
def get_assistant(request: Request):
    """What can be asked, the materials the program knows, what is being answered, and the results of this analysis."""
    session = request.state.session
    return {"labels": {name: function.label for name, function in FUNCTIONS.items()}, "cards": cards(session),
            "materials": [material.name for material in bands.MATERIALS],
            "answering": assistant.answering(session),          # before the results: it can end in between
            "messages": assistant.history(session)}


@router.post("/ask")
async def ask(request: Request, body: AssistantAskRequest):
    return await assistant.ask(request.state.session, body.question, _screen(body.screen))


@router.post("/run")
async def run(request: Request, body: AssistantRunRequest):
    if body.function not in FUNCTIONS or not set(body.others) <= set(FUNCTIONS):
        raise HTTPException(404, "The assistant has no such function.")
    about = About.from_json(body.about.model_dump()) if body.about is not None else None
    try:
        return await assistant.run(request.state.session, body.function, _screen(body.screen), body.question, about,
                                   body.others, body.instead_of)
    except assistant.NotAnswered as reason:
        raise HTTPException(503, str(reason))


@router.post("/messages/{message}/reading")
async def start_reading(request: Request, message: str, body: AssistantScreen):
    """Read whole articles about the peaks of this result; it is written again when that is done."""
    if not assistant.read_articles(request.state.session, message, _screen(body)):
        raise HTTPException(404, "There is nothing to read for this answer.")
    return {"success": True}


@router.delete("/messages/{message}/reading")
async def stop_reading(request: Request, message: str):
    await assistant.stop_reading(request.state.session, message)
    return {"success": True}


@router.delete("/searches")
async def switch_search_off():
    """The user does not want papers to be searched any more: nor does a question that is waiting for its turn."""
    literature.switch_off()
    return {"success": True}


@router.delete("/messages")
def delete_all(request: Request):
    assistant.forget(request.state.session)
    return {"success": True}


@router.delete("/messages/{message}")
def delete_one(request: Request, message: str):
    assistant.forget(request.state.session, message)
    return {"success": True}


@router.post("/messages/restore")
def restore(request: Request):
    """Undo the last removal."""
    if not assistant.bring_back(request.state.session):
        raise HTTPException(404, "There is no removed answer.")
    return {"success": True}


def _screen(screen: AssistantScreen) -> Screen:
    return Screen(**screen.model_dump())
