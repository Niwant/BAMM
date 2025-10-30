from fastapi import FastAPI, Query, HTTPException, Body, Request
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from contextlib import asynccontextmanager
from ngrok import ngrok
import uvicorn

import os
import glob
import shutil

from gen_t2m import BVHGenerator

NGROK_AUTH_TOKEN = os.getenv("NGROK_AUTH" , "")
APPLICATION_PORT = os.getenv("APPLICATION_PORT", 8080)

@asynccontextmanager
async def lifespan(app: FastAPI):
    # logger.info("Setting up Ngrok Tunnel")
    ngrok.set_auth_token(NGROK_AUTH_TOKEN)
    ngrok.forward(
        addr=APPLICATION_PORT,
        domain="relaxing-guiding-sailfish.ngrok-free.app"
    )
    yield
    # logger.info("Tearing Down Ngrok Tunnel")
    ngrok.disconnect()



app = FastAPI(lifespan=lifespan)

# Add CORS middleware FIRST (before other middleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*" , "http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*", "ngrok-skip-browser-warning"],
    expose_headers=["ngrok-skip-browser-warning"]
)

# Add middleware to handle ngrok warning bypass
@app.middleware("http")
async def add_ngrok_header(request, call_next):
    response = await call_next(request)
    response.headers["ngrok-skip-browser-warning"] = "true"
    return response

# Custom static file handler with ngrok bypass
@app.get("/mesh/public/{file_path:path}")
async def serve_static_files(file_path: str, request: Request):
    """Serve static files with ngrok warning bypass"""
    file_location = f"../web/mesh/public/{file_path}"
    if os.path.exists(file_location):
        response = FileResponse(
            file_location,
            headers={"ngrok-skip-browser-warning": "true"}
        )
        return response
    else:
        raise HTTPException(status_code=404, detail="File not found")

# Root redirect to handle ngrok warning
@app.get("/")
async def root():
    return RedirectResponse(url="/?ngrok-skip-browser-warning=true")

app.mount("/mesh/public", StaticFiles(directory="../web/mesh/public"), name="bvh_files")

generator = BVHGenerator()

# Handle preflight OPTIONS requests for CORS
@app.options("/generate-motion")
async def options_generate_motion():
    return {"message": "OK"}

@app.options("/add-motion-inbetween")
async def options_add_motion_inbetween():
    return {"message": "OK"}

@app.options("/add-motion-prefix")
async def options_add_motion_prefix():
    return {"message": "OK"}

@app.options("/add-motion-suffix")
async def options_add_motion_suffix():
    return {"message": "OK"}

@app.post("/generate-motion")
def generate_motion(request=Body(...)):
    print(request)
    text_prompt = "|".join(request['text_prompt'])
    print(text_prompt)

    try:
        OUTPUT_DIR = "generation/generation_name_nopredlen/animations/0"
        result = generator.create_bvh_from_in(text_prompt)

        if result is True:
            # ✅ Get only the latest .bvh file using max() on an iterator
            print("BVH SEARCH PATH:", OUTPUT_DIR)
            latest_bvh = max(
                glob.iglob(os.path.join(OUTPUT_DIR, "*.bvh")),
                key=os.path.getmtime,
                default=None
            )

            if latest_bvh:
                NEW_BVH_DIR = "../web/mesh/public"
                os.makedirs(NEW_BVH_DIR, exist_ok=True)
                new_bvh_path = os.path.join(NEW_BVH_DIR, os.path.basename(latest_bvh))
                shutil.copyfile(latest_bvh, new_bvh_path)

                print(f"✅ Copied latest BVH: {os.path.basename(latest_bvh)}")
                return {"success": True, "filenames": os.path.basename(latest_bvh)}
            else:
                return {
                    "success": True,
                    "message": "Motion generation successful, but no .bvh file found.",
                    "bvh_file": None
                }
        else:
            return {
                "success": False,
                "message": "Error running the script.",
                "stderr": result.stderr
            }

    except Exception as e:
        print("❌ INTERNAL SERVER ERROR:", str(e))
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/add-motion-inbetween")
def add_motion_inbetween(request=Body(...)):
    print(request)
    text_prompt = "|".join(request['text_prompt'])
    start_time = request.get('start_time', 2)
    end_time = request.get('end_time', 4)
    filename = request.get('filename', 'sample_between.bvh')
    print(text_prompt)
    # print("Insert Time:", insert_time)
    try:
        OUTPUT_DIR = "generation/generation_name_nopredlen/animations/0"
        result = generator.add_motion_inbetween(text_prompt , start_time, end_time , filename)

        if result is True:
            # ✅ Get only the latest .bvh file using max() on an iterator
            print("BVH SEARCH PATH:", OUTPUT_DIR)
            latest_bvh = max(
                glob.iglob(os.path.join(OUTPUT_DIR, "*.bvh")),
                key=os.path.getmtime,
                default=None
            )
            latest_bvh = "generation/generation_name_nopredlen/animations/0/sample_between.bvh"
            if latest_bvh:
                NEW_BVH_DIR = "../web/mesh/public"
                os.makedirs(NEW_BVH_DIR, exist_ok=True)
                new_bvh_path = os.path.join(NEW_BVH_DIR, os.path.basename(latest_bvh))
                shutil.copyfile(latest_bvh, new_bvh_path)

                print(f"✅ Copied latest BVH: {os.path.basename(latest_bvh)}")
                return {"success": True, "filenames": os.path.basename(latest_bvh)}
            else:
                return {
                    "success": True,
                    "message": "Motion generation successful, but no .bvh file found.",
                    "bvh_file": None
                }
        else:
            return {
                "success": False,
                "message": "Error running the script.",
                "stderr": result.stderr
            }

    except Exception as e:
        print("❌ INTERNAL SERVER ERROR:", str(e))
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/add-motion-prefix")
def add_motion_prefix(request=Body(...)):
    print(request)
    text_prompt = "|".join(request['text_prompt'])
    prefix_time = request.get('motion_length', 2)
    filename = request.get('filename', 'sample_prefix.bvh')
    print(text_prompt)
    # print("Insert Time:", insert_time)
    try:
        OUTPUT_DIR = "generation/generation_name_nopredlen/animations/0"
        result = generator.add_motion_prefix(text_prompt, prefix_time , filename)

        if result is True:
            # ✅ Get only the latest .bvh file using max() on an iterator
            print("BVH SEARCH PATH:", OUTPUT_DIR)
            latest_bvh = max(
                glob.iglob(os.path.join(OUTPUT_DIR, "*.bvh")),
                key=os.path.getmtime,
                default=None
            )
            latest_bvh = "generation/generation_name_nopredlen/animations/0/sample_prefix.bvh"
            if latest_bvh:
                NEW_BVH_DIR = "../web/mesh/public"
                os.makedirs(NEW_BVH_DIR, exist_ok=True)
                new_bvh_path = os.path.join(NEW_BVH_DIR, os.path.basename(latest_bvh))
                shutil.copyfile(latest_bvh, new_bvh_path)

                print(f"✅ Copied latest BVH: {os.path.basename(latest_bvh)}")
                return {"success": True, "filenames": os.path.basename(latest_bvh)}
            else:
                return {
                    "success": True,
                    "message": "Motion generation successful, but no .bvh file found.",
                    "bvh_file": None
                }
        else:
            return {
                "success": False,
                "message": "Error running the script.",
                "stderr": result.stderr
            }

    except Exception as e:
        print("❌ INTERNAL SERVER ERROR:", str(e))
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/add-motion-suffix")
def add_motion_suffix(request=Body(...)):
    print(request)
    text_prompt = "|".join(request['text_prompt'])
    suffix_time = request.get('motion_length', 2)
    filename = request.get('filename', 'sample_suffix.bvh')
    print(text_prompt)
    # print("Insert Time:", insert_time)
    try:
        OUTPUT_DIR = "generation/generation_name_nopredlen/animations/0"
        result = generator.add_motion_suffix(text_prompt, suffix_time, filename)

        if result is True:
            # ✅ Get only the latest .bvh file using max() on an iterator
            print("BVH SEARCH PATH:", OUTPUT_DIR)
            latest_bvh = max(
                glob.iglob(os.path.join(OUTPUT_DIR, "*.bvh")),
                key=os.path.getmtime,
                default=None
            )
            latest_bvh = "generation/generation_name_nopredlen/animations/0/sample_suffix.bvh"
            if latest_bvh:
                NEW_BVH_DIR = "../web/mesh/public"
                os.makedirs(NEW_BVH_DIR, exist_ok=True)
                new_bvh_path = os.path.join(NEW_BVH_DIR, os.path.basename(latest_bvh))
                shutil.copyfile(latest_bvh, new_bvh_path)

                print(f"✅ Copied latest BVH: {os.path.basename(latest_bvh)}")
                return {"success": True, "filenames": os.path.basename(latest_bvh)}
            else:
                return {
                    "success": True,
                    "message": "Motion generation successful, but no .bvh file found.",
                    "bvh_file": None
                }
        else:
            return {
                "success": False,
                "message": "Error running the script.",
                "stderr": result.stderr
            }

    except Exception as e:
        print("❌ INTERNAL SERVER ERROR:", str(e))
        raise HTTPException(status_code=500, detail=str(e))