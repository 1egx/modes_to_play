from runners.BUSI.runner import run_breast,load_models
from runners.BUSI.utils import calc_iou_from_files
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import FileResponse
import uvicorn
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import Response
from typing import List
import uuid
import base64
import os
import shutil

# === 新增导入 ===
import tempfile
import io
from PIL import Image
from fastapi import Body
from runners.digit.runner import run_digit
from runners.embryo.runner import run_embryo_single, run_embryo_batch
import pandas as pd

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


    # ========== 新增：胚胎预测接口 ==========
import pandas as pd

@app.post("/infer_embryo_single")
async def infer_embryo_single(
    age: int = Body(..., description="年龄"),
    em: float = Body(..., description="em值"),
    et_days: int = Body(..., description="ET天"),
    germ: float = Body(0, description="胚芽"),
    yolk_sac: float = Body(0, description="卵黄囊"),
    gestational_sac_long: float = Body(0, description="孕囊长"),
    gestational_sac_mean: float = Body(0, description="孕囊均值"),
    fetal_heart: float = Body(0, description="胎心"),
    iii_line_i: int = Body(0, description="Ⅲ线_Ⅰ"),
    iii_line_ii: int = Body(0, description="Ⅲ线_Ⅱ"),
    iii_line_ii_iii: int = Body(0, description="Ⅲ线_Ⅱ-Ⅲ"),
    iii_line_iii: int = Body(0, description="Ⅲ线_Ⅲ"),
    iii_line_effusion: int = Body(0, description="Ⅲ线_有积液"),
    iii_line_unclear: int = Body(0, description="Ⅲ线_欠清"),
    pregnancy_method: int = Body(0, description="助孕方式"),
    ckpt_path: str = Body(None, description="模型路径"),
):
    try:
        data_dict = {
            "年龄": age,
            "em": em,
            "ET天": et_days,
            "胚芽": germ,
            "卵黄囊": yolk_sac,
            "孕囊长": gestational_sac_long,
            "孕囊均值": gestational_sac_mean,
            "胎心": fetal_heart,
            "Ⅲ线_Ⅰ": iii_line_i,
            "Ⅲ线_Ⅱ": iii_line_ii,
            "Ⅲ线_Ⅱ-Ⅲ": iii_line_ii_iii,
            "Ⅲ线_Ⅲ": iii_line_iii,
            "Ⅲ线_有积液": iii_line_effusion,
            "Ⅲ线_欠清": iii_line_unclear,
            "助孕方式": pregnancy_method,
}

        result = run_embryo_single(data_dict, ckpt_path)

        return {
            "prediction": result["prediction"],
            "prediction_text": "正常" if result["prediction"] == 0 else "流产",
            "probability": result["probability"],
            "probability_text": f"{result['probability']:.2%}"
        }
    except Exception as e:
        import traceback
        traceback.print_exc()
        return {"error": str(e)}

@app.post("/infer_embryo_batch")
async def infer_embryo_batch(
    file: UploadFile = File(...),
    ckpt_path: str = Body(None),
):
    try:
        # 保存上传的Excel文件
        with tempfile.NamedTemporaryFile(delete=False, suffix='.xlsx') as tmp:
            tmp.write(await file.read())
            file_path = tmp.name

        # 读取Excel文件
        from runners.embryo.runner import run_embryo_batch
        df = pd.read_excel(file_path)

        # 预测
        results = run_embryo_batch(df, ckpt_path)

        # 组合原始数据和预测结果
        output_data = []
        for idx, (row, result) in enumerate(zip(df.to_dict('records'), results)):
            output_row = {
                "index": idx,
                "原始数据": {
                    "年龄": row.get("年龄", 0),
                    "em": row.get("em", 0),
                    "ET天": row.get("ET天", 0),
                    "胚芽": row.get("胚芽", 0),
                    "卵黄囊": row.get("卵黄囊", 0),
                    "孕囊长": row.get("孕囊长", 0),
                    "孕囊均值": row.get("孕囊均值", 0),
                    "胎心": row.get("胎心", 0),
                    "助孕方式": row.get("助孕方式", 0),
                },
"预测结果": result["prediction"],
                "预测结果文本": "正常" if result["prediction"] == 0 else "流产",
                "预测概率": result["probability"],
                "预测概率文本": f"{result['probability']:.2%}",
            }
            output_data.append(output_row)

        # 清理临时文件
        os.unlink(file_path)

        return {"results": output_data}
    except Exception as e:
        import traceback
        traceback.print_exc()
        return {"error": str(e)}

    # ========== 新增：手写数字识别接口 ==========
from runners.digit.runner import run_digit
@app.post("/infer_digit")
async def infer_digit(
    file: UploadFile = File(None),
    image_base64: str = Body(None),
    ckpt_path: str = Body("runners/digit/CE_Batch_ReLU_Dropout_best.ckpt"),
):
    try:
        # 1. 保存图片
        if file is not None:
            with tempfile.NamedTemporaryFile(delete=False, suffix='.png') as tmp:
                tmp.write(await file.read())
                image_path = tmp.name
        elif image_base64:
            # base64 -> 图片
            if image_base64.startswith('data:image'):
                image_base64 = image_base64.split(',')[1]
            img_bytes = base64.b64decode(image_base64)
            img = Image.open(io.BytesIO(img_bytes)).convert('L')
            with tempfile.NamedTemporaryFile(delete=False, suffix='.png') as tmp:
                img.save(tmp, format='PNG')
                image_path = tmp.name
        else:
            return {"error": "No image provided"}

        # 2. 调用 digit 预测
        result = run_digit(image_path, ckpt_path)

        # 3. 返回预测和概率
        return result
    except Exception as e:
        import traceback
        traceback.print_exc()
        return {"error": str(e)}

@app.post("/infer")
async def infer(file1: UploadFile = File(...), file2: List[UploadFile] = File(None), model: str = Form(...)):
    try:
        import uuid, os

        # 处理第一张图片
        file_id1 = str(uuid.uuid4())
        input_path1 = f"uploads/{file_id1}.jpg"
        output_path1 = f"outputs/{file_id1}.jpg"
        input_masks = []  # 存储所有 mask 文件路径
        output_mask = f"outputs/{file_id1}_mask.png"

        with open(input_path1, "wb") as f:
            f.write(await file1.read())

        # 处理多个 mask 文件
        if file2:
            for mask_file in file2:
                file_id = str(uuid.uuid4())
                mask_path = f"uploads/{file_id}.jpg"
                with open(mask_path, "wb") as f:
                    f.write(await mask_file.read())
                input_masks.append(mask_path)


        miou_value = None

        if model == "breast":
            run_breast(input_path1, output_path1, output_mask)

            if output_mask and input_masks:
                miou_value = f'分割的mask和原mask的IoU值为:{float(calc_iou_from_files(output_mask, input_masks))}'
                print(f"IoU值: {miou_value}")

        # 读取结果图片并转换为 base64
        with open(output_path1, "rb") as f:
            image_data = f.read()
            image_base64 = base64.b64encode(image_data).decode('utf-8')
        with open(output_mask, 'rb') as f:
            mask_image_data = f.read()
            mask_image_base64 = base64.b64encode(mask_image_data).decode('utf-8')
        # 返回 JSON 格式的响应
        response_data = {
            "result1": f"data:image/jpeg;base64,{image_base64}",
            'result2': f"data:image/png;base64,{mask_image_base64}",
            "miou": miou_value
        }

        return response_data

    except Exception as e:
        print("🔥 真实报错:", e)
        import traceback
        traceback.print_exc()
        return {"error": str(e)}

load_models()

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)