import axios from 'axios'

const BASE_URL = 'http://localhost:8000'
// const BASE_URL = ''

// 胚胎预测 - 单个预测
export const inferEmbryoSingle = async (data) => {
  const res = await axios.post(`${BASE_URL}/infer_embryo_single`, data)
  return res.data
}

// 胚胎预测 - 批量预测
export const inferEmbryoBatch = async (file) => {
  const formData = new FormData()
  formData.append('file', file)
  const res = await axios.post(`${BASE_URL}/infer_embryo_batch`, formData)
  return res.data
}

// 手写数字识别接口（支持图片或base64画板）
export const inferDigit = async ({ file, imageBase64, ckptPath }) => {
  const formData = new FormData()
  if (file) {
    formData.append('file', file)
  }
  if (imageBase64) {
    formData.append('image_base64', imageBase64)
  }
  if (ckptPath) {
    formData.append('ckpt_path', ckptPath)
  }
  const res = await axios.post(
    `${BASE_URL}/infer_digit`,
    formData,
    { responseType: 'json' }
  )
  return res.data
}

// 推理接口
export const inferImage = async (model, file, maskFiles = null) => {
  const formData = new FormData()
  formData.append('file1', file)
  formData.append('model', model)
  if (maskFiles && maskFiles.length > 0) {
    // 添加多个 mask 文件，都使用 file2 作为字段名
    maskFiles.forEach(maskFile => {
      formData.append('file2', maskFile)
    })
  }

  const res = await axios.post(
    `${BASE_URL}/infer`,
    formData,
    {
      responseType: 'json'
    }
  )

  // 后端返回的格式：{ "result1": "图片数据", "result2": "mask图片数据", "miou": "miou值" }
  console.log('后端返回的完整数据:', res.data)

  // 处理返回的数据
  if (res.data && typeof res.data === 'object') {
    // 检查是否有 result1（结果图片）
    if (res.data.result1) {
      let result1
      let result2
      let metrics = null

      // 处理 result1
      if (typeof res.data.result1 === 'string') {
        result1 = res.data.result1
      } else if (res.data.result1 instanceof Blob) {
        result1 = URL.createObjectURL(res.data.result1)
      }

      // 处理 result2（mask 图片）
      if (res.data.result2) {
        if (typeof res.data.result2 === 'string') {
          result2 = res.data.result2
        } else if (res.data.result2 instanceof Blob) {
          result2 = URL.createObjectURL(res.data.result2)
        }
      }

      // 检查是否有 miou 值
      if (res.data.miou !== undefined && res.data.miou !== null) {
        let miouValue
        if (typeof res.data.miou === 'number') {
          miouValue = res.data.miou
        } else if (typeof res.data.miou === 'string') {
          const match = res.data.miou.match(/([\d.]+)/)
          if (match) {
            miouValue = parseFloat(match[1])
          }
        }

        if (miouValue !== undefined) {
          metrics = {
            miou: miouValue
          }
        }
      }

      if (!result1) {
        throw new Error('无法解析后端返回的图片数据')
      }

      // 直接返回原始数据格式，包含 result1 和 result2
      return {
        result1,
        result2,
        miou: metrics?.miou
      }
    }
  }

  // 如果无法解析，返回错误
  throw new Error('后端返回的数据格式不正确')
}

// 清理文件
export const clearFiles = async () => {
  return axios.post(`${BASE_URL}/clear_files`)
}

export default {
  inferImage,
  clearFiles
}