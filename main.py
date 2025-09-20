from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from openai import AsyncOpenAI
from .graph import graph
import tempfile
import os
from dotenv import load_dotenv

load_dotenv()
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

openai = AsyncOpenAI()

@app.post("/voice-chat")
async def voice_chat(audio_file: UploadFile = File(...)):
    tmp_file_path = None
    try:
        print(f"Received audio file: {audio_file.filename}, content_type: {audio_file.content_type}")
        
        with tempfile.NamedTemporaryFile(delete=False, suffix=".webm") as tmp_file:
            content = await audio_file.read()
            tmp_file.write(content)
            tmp_file_path = tmp_file.name

        try:
            with open(tmp_file_path, 'rb') as audio_file_obj:
                transcript_response = await openai.audio.transcriptions.create(
                    model="whisper-1",
                    file=audio_file_obj
                )
                text = transcript_response.text
                print(f"User said: {text}")
        except Exception as e:
            print(f"Whisper STT Error: {e}")
            raise HTTPException(status_code=500, detail=f"Speech recognition error: {e}")

        messages = [{"role": "user", "content": text}]
        
        assistant_response = ""
        try:
            print("Processing with graph...")
            for event in graph.stream({"messages": messages}, stream_mode="values"):
                print(f"Graph event: {event}")
                if 'messages' in event and len(event['messages']) > 1:
                    last_message = event['messages'][-1]
                    if hasattr(last_message, 'content'):
                        assistant_response = last_message.content
                    elif isinstance(last_message, dict) and 'content' in last_message:
                        assistant_response = last_message['content']
                    else:
                        assistant_response = str(last_message)
                    print(f"Assistant response extracted: {assistant_response}")
                    break
            
            if not assistant_response:
                assistant_response = "I understand you said: " + text + ". How can I help you with that?"
                
        except Exception as e:
            print(f"Graph processing error: {e}")
            assistant_response = f"I heard you say '{text}'. I'm having trouble processing that right now, but I'm here to help!"

        print(f"Final assistant response: {assistant_response}")

        async def generate_audio():
            try:
                async with openai.audio.speech.with_streaming_response.create(
                    model="tts-1",
                    voice='nova',
                    input=assistant_response,
                    response_format='mp3'
                ) as response:
                    async for chunk in response.iter_bytes():
                        yield chunk
            except Exception as e:
                print(f"Error during TTS: {e}")
                raise HTTPException(status_code=500, detail=f"TTS error: {e}")

        return StreamingResponse(
            generate_audio(),
            media_type="audio/mpeg",
            headers={"Content-Disposition": "attachment; filename=response.mp3"}
        )

    except HTTPException:
        raise
    except Exception as e:
        print(f"Unexpected error: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if tmp_file_path and os.path.exists(tmp_file_path):
            try:
                os.unlink(tmp_file_path)
            except Exception as e:
                print(f"Error cleaning up files: {e}")

@app.get("/health")
async def health_check():
    return {"status": "healthy"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)