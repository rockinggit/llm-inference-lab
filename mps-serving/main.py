from fastapi import FastAPI
from pydantic import BaseModel
from model import generate_reply

app = FastAPI()


class GenerateRequest(BaseModel):
    prompt: str
    max_new_tokens: int = 200


@app.post("/generate")
def generate(req: GenerateRequest):
    reply = generate_reply(req.prompt, req.max_new_tokens)
    return {"reply": reply}


@app.get("/")
def health():
    return {"status": "ok"}


from fastapi.responses import StreamingResponse
from model import generate_stream

@app.post("/generate_stream")
def generate_stream_endpoint(req: GenerateRequest):
    return StreamingResponse(
        generate_stream(req.prompt, req.max_new_tokens),
        media_type="text/plain",
    )
