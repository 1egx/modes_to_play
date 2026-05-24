from runners.BUSI.runner import run_breast
from runners.BUSI.utils import calc_iou_from_files
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import FileResponse
import uvicorn
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import Response
import uuid
import base64
import os
import shutil

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/outputs", StaticFiles(directory="outputs"), name="outputs")

@app.post("/clear_files")
async def clear_files():
    """清理上传和输出的文件"""
    try:
        # 清理uploads目录
        if os.path.exists("uploads"):
            for file in os.listdir("uploads"):
                file_path = os.path.join("uploads", file)
                if os.path.isfile(file_path):
                    os.remove(file_path)

        # 清理outputs目录
        if os.path.exists("outputs"):
            for file in os.listdir("outputs"):
                file_path = os.path.join("outputs", file)
                if os.path.isfile(file_path):
                    os.remove(file_path)

        return {"message": "文件清理完成"}

    except Exception as e:
        return {"error": str(e)}

@app.post("/infer")
async def infer(file1: UploadFile = File(...), file2: UploadFile = File(None), model: str = Form(...)):
    try:
        import uuid, os

        # 处理第一张图片
        file_id1 = str(uuid.uuid4())
        file_id2 = None
        input_path1 = f"uploads/{file_id1}.jpg"
        output_path1 = f"outputs/{file_id1}.jpg"
        input_mask = None
        output_mask = None

        with open(input_path1, "wb") as f:
            f.write(await file1.read())

        if file2:
            file_id2 = str(uuid.uuid4())
            input_mask = f"uploads/{file_id2}.jpg"
            output_mask = f"outputs/{file_id2}.jpg"
            with open(input_mask, "wb") as f:
                f.write(await file2.read())

        miou_value = None

        if model == "breast":
            run_breast(input_path1, output_path1, output_mask)

            if output_mask:
                miou_value = calc_iou_from_files(input_mask, output_mask)
                print(f"IoU值: {miou_value}")

        # 读取结果图片并转换为 base64
        with open(output_path1, "rb") as f:
            image_data = f.read()
            image_base64 = base64.b64encode(image_data).decode('utf-8')

        # 返回 JSON 格式的响应
        response_data = {
            "result1": f"data:image/jpeg;base64,{image_base64}",
            "miou": miou_value
        }

        return response_data

    except Exception as e:
        print("🔥 真实报错:", e)
        import traceback
        traceback.print_exc()
        return {"error": str(e)}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)