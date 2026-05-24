<template>
  <div class="upload-panel">
    <!-- digit模式：上传/画板切换 -->
    <template v-if="props.model === 'digit'">
      <div class="header">
        <h2>当前模型：{{ getModelName(model) }}</h2>
        <p class="description">{{ getModelDescription(model) }}</p>
      </div>
      <div style="display: flex; gap: 16px; margin-bottom: 20px; justify-content: center;">
        <button :class="['tab-btn', digitMode==='upload'&&'active']" @click="digitMode='upload'">上传图片</button>
        <button :class="['tab-btn', digitMode==='draw'&&'active']" @click="digitMode='draw'">手写画板</button>
      </div>
      <div v-if="digitMode==='upload'">
        <div class="upload-area" @click="triggerFileInput" @dragover.prevent @drop.prevent="handleDrop">
          <input ref="fileInput" type="file" @change="handleFile" accept="image/*" style="display: none;" />
          <div class="upload-icon">📤</div>
          <p v-if="!file">点击或拖拽上传手写数字图片</p>
          <p v-else class="file-name">{{ file.name }}</p>
        </div>
      </div>
      <div v-else style="text-align:center;">
        <canvas ref="drawCanvas" :width="canvasWidth" :height="canvasHeight"
          style="border:2px solid #bdc3c7; border-radius:10px; background:#fff; touch-action:none;"
          @mousedown="handleCanvasDown" @mousemove="handleCanvasMove" @mouseup="handleCanvasUp" @mouseleave="handleCanvasUp"
          @touchstart="handleCanvasDown" @touchmove="handleCanvasMove" @touchend="handleCanvasUp"
        ></canvas>
        <div style="margin-top:10px;">
          <button @click="clearCanvas" style="margin-right:10px;">清空画板</button>
        </div>
      </div>
      <button @click="submit" class="submit-btn" :disabled="loading">
        <span v-if="loading" class="loading-spinner">⏳</span>
        {{ loading ? '识别中...' : '开始识别' }}
      </button>
      <!-- 结果展示 -->
      <div v-if="predictResult" class="digit-result-section">
        <h3>识别结果：<span style="font-size:2em; color:#1976d2;">{{ predictResult.predict }}</span></h3>
        <div class="prob-bar-list">
          <div v-for="(prob, idx) in predictResult.probabilities" :key="idx" class="prob-bar-item">
            <span class="prob-label">{{ idx }}</span>
            <div class="prob-bar-outer">
              <div class="prob-bar-inner" :style="{
                width: (prob*100).toFixed(1)+'%',
                background: idx==predictResult.predict?'#ff9800':'#90caf9',
                boxShadow: idx==predictResult.predict?'0 0 8px #ff9800':'none'
              }"></div>
            </div>
            <span class="prob-value" :style="{color:idx==predictResult.predict?'#ff9800':'#333'}">{{ (prob*100).toFixed(1) }}%</span>
          </div>
        </div>
      </div>
    </template>

    <!-- embryo模式：手动输入/批量上传切换 -->
    <template v-if="props.model === 'embryo'">
      <div class="header">
        <h2>当前模型：{{ getModelName(model) }}</h2>
        <p class="description">{{ getModelDescription(model) }}</p>
      </div>
      <div style="display: flex; gap: 16px; margin-bottom: 20px; justify-content: center;">
        <button :class="['tab-btn', embryoMode==='single'&&'active']" @click="embryoMode='single'">手动输入</button>
        <button :class="['tab-btn', embryoMode==='batch'&&'active']" @click="embryoMode='batch'">批量上传</button>
      </div>

      <!-- 单个输入模式 -->
      <div v-if="embryoMode==='single'" class="embryo-input-form">
        <div class="form-grid">
          <div class="form-group">
            <label>年龄 *</label>
            <input type="number" v-model.number="embryoForm.age" placeholder="请输入年龄" required />
          </div>
          <div class="form-group">
            <label>em值 *</label>
            <input type="number" step="0.1" v-model.number="embryoForm.em" placeholder="请输入em值" required />
          </div>
          <div class="form-group">
            <label>ET天 *</label>
            <input type="number" v-model.number="embryoForm.et_days" placeholder="请输入ET天数" required />
          </div>
          <div class="form-group">
            <label>胚芽</label>
            <input type="number" step="0.1" v-model.number="embryoForm.germ" placeholder="请输入胚芽值" />
          </div>
          <div class="form-group">
            <label>卵黄囊</label>
            <input type="number" step="0.1" v-model.number="embryoForm.yolk_sac" placeholder="请输入卵黄囊值" />
          </div>
          <div class="form-group">
            <label>孕囊长</label>
            <input type="number" step="0.1" v-model.number="embryoForm.gestational_sac_long" placeholder="请输入孕囊长" />
          </div>
          <div class="form-group">
            <label>孕囊均值</label>
            <input type="number" step="0.1" v-model.number="embryoForm.gestational_sac_mean" placeholder="请输入孕囊均值" />
          </div>
          <div class="form-group">
            <label>胎心</label>
            <input type="number" step="0.1" v-model.number="embryoForm.fetal_heart" placeholder="请输入胎心值" />
          </div>
          <div class="form-group">
            <label>助孕方式</label>
            <select v-model.number="embryoForm.pregnancy_method">
<option :value="0">鲜胚</option>
              <option :value="1">冻胚</option>
            </select>
          </div>
          <div class="form-group">
            <label>Ⅲ线类型</label>
            <select v-model.number="embryoForm.iii_line_type">
              <option :value="1">Ⅰ</option>
              <option :value="2">Ⅱ</option>
              <option :value="3">Ⅱ-Ⅲ</option>
              <option :value="4">Ⅲ</option>
            </select>
          </div>
        </div>
        <button @click="submitEmbryoSingle" class="submit-btn" :disabled="loading">
          <span v-if="loading" class="loading-spinner">⏳</span>
          {{ loading ? '预测中...' : '开始预测' }}
        </button>

        <!-- 单个预测结果 -->
        <div v-if="embryoSingleResult" class="embryo-result-section">
          <h3>预测结果</h3>
          <div class="embryo-result-cards">
            <div class="result-card">
              <div class="result-label">妊娠结局</div>
              <div class="result-value" :class="embryoSingleResult.prediction === 0 ? 'normal' : 'miscarry'">
                {{ embryoSingleResult.prediction_text }}
              </div>
            </div>
            <div class="result-card">
              <div class="result-label">预测概率</div>
              <div class="result-value prob">{{ embryoSingleResult.probability_text }}</div>
            </div>
          </div>
        </div>
      </div>

      <!-- 批量上传模式 -->
      <div v-else class="embryo-batch-upload">
        <div class="upload-area" @click="triggerExcelInput" @dragover.prevent @drop.prevent="handleExcelDrop">
          <input ref="excelInput" type="file" @change="handleExcelFile" accept=".xlsx,.xls" style="display: none;" />
          <div class="upload-icon">📊</div>
          <p v-if="!excelFile">点击或拖拽上传Excel文件</p>
          <p v-else class="file-name">{{ excelFile.name }}</p>
        </div>
        <button @click="submitEmbryoBatch" class="submit-btn" :disabled="!excelFile || loading">
          <span v-if="loading" class="loading-spinner">⏳</span>
          {{ loading ? '预测中...' : '开始批量预测' }}
        </button>

        <!-- 批量预测结果表格 -->
        <div v-if="embryoBatchResults && embryoBatchResults.length > 0" class="embryo-batch-results">
          <h3>批量预测结果</h3>
          <div class="results-table-wrapper">
            <table class="results-table">
              <thead>
                <tr>
                  <th>序号</th>
                  <th>年龄</th>
                  <th>em</th>
                  <th>ET天</th>
                  <th>胚芽</th>
                  <th>卵黄囊</th>
                  <th>孕囊长</th>
                  <th>孕囊均值</th>
                  <th>胎心</th>
                  <th>助孕方式</th>
                  <th>预测结果</th>
                  <th>预测概率</th>
                </tr>
              </thead>
              <tbody>
                <tr v-for="(result, idx) in embryoBatchResults" :key="idx">
                  <td>{{ result.index + 1 }}</td>
                  <td>{{ result.原始数据.年龄 }}</td>
                  <td>{{ result.原始数据.em }}</td>
                  <td>{{ result.原始数据.ET天 }}</td>
                  <td>{{ result.原始数据.胚芽 }}</td>
                  <td>{{ result.原始数据.卵黄囊 }}</td>
                  <td>{{ result.原始数据.孕囊长 }}</td>
                  <td>{{ result.原始数据.孕囊均值 }}</td>
                  <td>{{ result.原始数据.胎心 }}</td>
                  <td>{{ result.原始数据.助孕方式 === 0 ? '鲜胚' : '冻胚' }}</td>
                  <td :class="['prediction-cell', result.预测结果 === 0 ? 'normal' : 'miscarry']">
                    {{ result.预测结果文本 }}
                  </td>
                  <td>{{ result.预测概率文本 }}</td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </template>

    <!-- breast 模式专用 -->
    <template v-if="props.model === 'breast'">
      <div class="header">
        <h2>当前模型：{{ getModelName(model) }}</h2>
        <p class="description">{{ getModelDescription(model) }}</p>
      </div>

      <div class="upload-section">
        <div class="breast-upload-container">
          <!-- B超图上传 -->
          <div class="upload-area" @click="triggerFileInput" @dragover.prevent @drop.prevent="handleDrop">
            <input
              ref="fileInput"
              type="file"
              @change="handleFile"
              accept="image/*"
              style="display: none;"
            />
            <div class="upload-icon">📤</div>
            <div v-if="!file" class="upload-text">
              <strong>B超图</strong>
              <br />
              <span class="upload-hint">点击或拖拽上传B超图像</span>
            </div>
            <div v-else class="file-info">
              <p class="file-name">{{ file.name }}</p>
              <button class="delete-btn" @click.stop="removeFile" title="删除图片">✕</button>
            </div>
          </div>

          <!-- mask图上传 -->
          <div class="upload-area mask-upload-area" @click="triggerMaskFileInput" @dragover.prevent @drop.prevent="handleMaskDrop">
            <input
              ref="maskFileInput"
              type="file"
              @change="handleMaskFile"
              accept="image/*"
              multiple
              style="display: none;"
            />
            <div class="upload-icon">🎭</div>
            <div v-if="maskFiles.length === 0" class="upload-text">
              <strong>原始Mask图</strong>
              <br />
              <span class="upload-hint">（可选）点击或拖拽上传原始mask图像，支持多选</span>
            </div>
            <div v-else class="mask-files-list">
              <div v-for="(maskFile, index) in maskFiles" :key="index" class="mask-file-item">
                <span class="mask-file-name">{{ maskFile.name }}</span>
                <button class="delete-btn-small" @click.stop="removeMaskFile(index)" title="删除">✕</button>
              </div>
              <div class="add-more-hint">
                <span>点击添加更多文件</span>
              </div>
            </div>
          </div>
        </div>

        <button
          @click="submit"
          class="submit-btn"
          :disabled="!file || loading"
        >
          <span v-if="loading" class="loading-spinner">⏳</span>
          {{ loading ? '识别中...' : '开始识别' }}
        </button>
      </div>

      <!-- miou等指标显示框 -->
      <div v-if="metrics" class="metrics-section">
        <h3>评估指标</h3>
        <div class="metrics-card">
          <div v-if="metrics.miou !== undefined" class="metric-item">
            <span class="metric-label">IoU:</span>
            <span class="metric-value">{{ (metrics.miou * 100).toFixed(2) }}%</span>
          </div>
        </div>
      </div>

      <div v-if="resultImg1" class="result-section">
        <h3>识别结果</h3>
        <div class="result-cards-container" style="display: flex; flex-wrap: wrap; gap: 20px; width: 100%;">
          <div v-if="resultImg1" class="result-card" style="flex: 0 0 calc(50% - 10px); max-width: none;">
            <h4>分割结果</h4>
            <img :src="resultImg1" alt="识别结果" />
            <button class="download-btn" @click="downloadImage(resultImg1, 'segmentation_result.jpg')">
              ⬇️ 下载图片
            </button>
          </div>
          <div v-if="resultImg2" class="result-card" style="flex: 0 0 calc(50% - 10px); max-width: none;">
            <h4>Mask</h4>
            <img :src="resultImg2" alt="Mask结果" />
            <button class="download-btn" @click="downloadImage(resultImg2, 'mask_result.png')">
              ⬇️ 下载图片
            </button>
          </div>
        </div>
      </div>
    </template>
  </div>
</template>

<script setup>
import { ref, watch, onUnmounted } from 'vue'
import { inferImage, clearFiles, inferEmbryoSingle, inferEmbryoBatch } from '../api/api'

const props = defineProps(['model'])

// digit模式相关
const digitMode = ref('upload') // 'upload' or 'draw'
const drawCanvas = ref(null)
const drawCtx = ref(null)
const drawing = ref(false)
const lastPoint = ref({ x: 0, y: 0 })
const predictResult = ref(null) // { predict, probabilities }
const canvasWidth = 224
const canvasHeight = 224

// embryo模式相关
const embryoMode = ref('single') // 'single' or 'batch'
const embryoForm = ref({
  age: null,
  em: null,
  et_days: null,
  germ: 0,
  yolk_sac: 0,
  gestational_sac_long: 0,
  gestational_sac_mean: 0,
  fetal_heart: 0,
  iii_line_type: 1,
  pregnancy_method: 0
})
const embryoSingleResult = ref(null)
const embryoBatchResults = ref([])
const excelFile = ref(null)
const excelInput = ref(null)

const file = ref(null)
const maskFiles = ref([])
const resultImg1 = ref('')
const resultImg2 = ref('')
const fileInput = ref(null)
const maskFileInput = ref(null)
const loading = ref(false)
const metrics = ref(null)

// 监听模型切换，清除文件和结果
watch(() => props.model, async () => {
  // 清理后端文件
  try {
    await clearFiles()
  } catch (error) {
    console.warn('清理后端文件失败:', error)
  }

  // 清理前端对象URL
  if (resultImg1.value) {
    URL.revokeObjectURL(resultImg1.value)
  }
  if (resultImg2.value) {
    URL.revokeObjectURL(resultImg2.value)
  }

  file.value = null
  maskFiles.value = []
  resultImg1.value = ''
  resultImg2.value = ''
  metrics.value = null
  if (fileInput.value) {
    fileInput.value.value = ''
  }
  if (maskFileInput.value) {
    maskFileInput.value.value = ''
  }
})

// 监听 digitMode 变化，初始化画板
watch([() => props.model, () => digitMode.value], ([newModel, newDigitMode]) => {
  if (newModel === 'digit' && newDigitMode === 'draw') {
    nextTick(() => {
      initCanvas()
    })
  }
})

// 组件卸载时清理对象URL
onUnmounted(() => {
  if (resultImg1.value) {
    URL.revokeObjectURL(resultImg1.value)
  }
  if (resultImg2.value) {
    URL.revokeObjectURL(resultImg2.value)
  }
})

const getModelName = (model) => {
  const names = {
    digit: '手写数字识别',
    embryo: '胚胎检测',
    breast: '乳腺B超'
  }
  return names[model] || model
}

// 胚胎预测相关函数
const triggerExcelInput = () => {
  excelInput.value.click()
}

const handleExcelFile = (e) => {
  const selectedFile = e.target.files[0]
  if (selectedFile && (selectedFile.name.endsWith('.xlsx') || selectedFile.name.endsWith('.xls'))) {
    excelFile.value = selectedFile
    embryoBatchResults.value = []
  } else {
    alert('请上传Excel文件')
  }
}

const handleExcelDrop = (e) => {
  e.preventDefault()
  const droppedFile = e.dataTransfer.files[0]
  if (droppedFile && (droppedFile.name.endsWith('.xlsx') || droppedFile.name.endsWith('.xls'))) {
    excelFile.value = droppedFile
    embryoBatchResults.value = []
  }
}

const submitEmbryoSingle = async () => {
  if (!embryoForm.value.age || !embryoForm.value.em || !embryoForm.value.et_days) {
    alert('请填写必填项（年龄、em值、ET天）')
    return
  }

  loading.value = true
  embryoSingleResult.value = null

  try {
    // 将Ⅲ线类型转换为对应的列值
    const iiiLineMap = {
      1: { 'Ⅲ线_Ⅰ': 1, 'Ⅲ线_Ⅱ': 0, 'Ⅲ线_Ⅱ-Ⅲ': 0, 'Ⅲ线_Ⅲ': 0, 'Ⅲ线_有积液': 0, 'Ⅲ线_欠清': 0 },
      2: { 'Ⅲ线_Ⅰ': 0, 'Ⅲ线_Ⅱ': 1, 'Ⅲ线_Ⅱ-Ⅲ': 0, 'Ⅲ线_Ⅲ': 0, 'Ⅲ线_有积液': 0, 'Ⅲ线_欠清': 0 },
      3: { 'Ⅲ线_Ⅰ': 0, 'Ⅲ线_Ⅱ': 0, 'Ⅲ线_Ⅱ-Ⅲ': 1, 'Ⅲ线_Ⅲ': 0, 'Ⅲ线_有积液': 0, 'Ⅲ线_欠清': 0 },
      4: { 'Ⅲ线_Ⅰ': 0, 'Ⅲ线_Ⅱ': 0, 'Ⅲ线_Ⅱ-Ⅲ': 0, 'Ⅲ线_Ⅲ': 1, 'Ⅲ线_有积液': 0, 'Ⅲ线_欠清': 0 }
    }

    const iiiLineValues = iiiLineMap[embryoForm.value.iii_line_type] || iiiLineMap[1]

    const data = {
      age: embryoForm.value.age,
      em: embryoForm.value.em,
      et_days: embryoForm.value.et_days,
      germ: embryoForm.value.germ,
      yolk_sac: embryoForm.value.yolk_sac,
      gestational_sac_long: embryoForm.value.gestational_sac_long,
      gestational_sac_mean: embryoForm.value.gestational_sac_mean,
      fetal_heart: embryoForm.value.fetal_heart,
      iii_line_i: iiiLineValues['Ⅲ线_Ⅰ'],
      iii_line_ii: iiiLineValues['Ⅲ线_Ⅱ'],
      iii_line_ii_iii: iiiLineValues['Ⅲ线_Ⅱ-Ⅲ'],
      iii_line_iii: iiiLineValues['Ⅲ线_Ⅲ'],
      iii_line_effusion: iiiLineValues['Ⅲ线_有积液'],
      iii_line_unclear: iiiLineValues['Ⅲ线_欠清'],
      pregnancy_method: embryoForm.value.pregnancy_method
    }

    const result = await inferEmbryoSingle(data)
    embryoSingleResult.value = result
  } catch (e) {
    console.error(e)
    alert('预测失败，请重试')
  } finally {
    loading.value = false
  }
}

const submitEmbryoBatch = async () => {
  if (!excelFile.value) {
    alert('请上传Excel文件')
    return
  }

  loading.value = true
  embryoBatchResults.value = []

  try {
    const result = await inferEmbryoBatch(excelFile.value)
    if (result.error) {
      alert(result.error)
    } else {
      embryoBatchResults.value = result.results
    }
  } catch (e) {
    console.error(e)
    alert('批量预测失败，请重试')
  } finally {
    loading.value = false
  }
}

import { onMounted, nextTick } from 'vue'

const initCanvas = () => {
  if (drawCanvas.value) {
    drawCtx.value = drawCanvas.value.getContext('2d')
    clearCanvas()
  }
}

onMounted(() => {
  nextTick(() => {
    initCanvas()
  })
})
const clearCanvas = () => {
  if (drawCtx.value) {
    drawCtx.value.fillStyle = '#fff'
    drawCtx.value.fillRect(0, 0, canvasWidth, canvasHeight)
  }
}
const handleCanvasDown = (e) => {
  drawing.value = true
  const rect = drawCanvas.value.getBoundingClientRect()
  lastPoint.value = {
    x: (e.touches ? e.touches[0].clientX : e.clientX) - rect.left,
    y: (e.touches ? e.touches[0].clientY : e.clientY) - rect.top
  }
}
const handleCanvasMove = (e) => {
  if (!drawing.value) return
  const rect = drawCanvas.value.getBoundingClientRect()
  const x = (e.touches ? e.touches[0].clientX : e.clientX) - rect.left
  const y = (e.touches ? e.touches[0].clientY : e.clientY) - rect.top
  drawCtx.value.strokeStyle = '#111'
  drawCtx.value.lineWidth = 16
  drawCtx.value.lineCap = 'round'
  drawCtx.value.beginPath()
  drawCtx.value.moveTo(lastPoint.value.x, lastPoint.value.y)
  drawCtx.value.lineTo(x, y)
  drawCtx.value.stroke()
  lastPoint.value = { x, y }
}
const handleCanvasUp = () => {
  drawing.value = false
}

const getModelDescription = (model) => {
  const descriptions = {
    digit: '上传手写数字图片，识别其中的数字',
    embryo: '上传胚胎数据',
    breast: '上传乳腺B超图像'
  }
  return descriptions[model] || ''
}

const handleFile = (e) => {
  const selectedFile = e.target.files[0]
  if (selectedFile && selectedFile.type.startsWith('image/')) {
    file.value = selectedFile
  }
}

const handleMaskFile = (e) => {
  const files = Array.from(e.target.files)
  files.forEach(file => {
    if (file.type.startsWith('image/')) {
      maskFiles.value.push(file)
    }
  })
}

const handleDrop = (e) => {
  e.preventDefault()
  const droppedFile = e.dataTransfer.files[0]
  if (droppedFile && droppedFile.type.startsWith('image/')) {
    file.value = droppedFile
  }
}

const handleMaskDrop = (e) => {
  e.preventDefault()
  const files = Array.from(e.dataTransfer.files)
  files.forEach(file => {
    if (file.type.startsWith('image/')) {
      maskFiles.value.push(file)
    }
  })
}

const triggerFileInput = () => {
  fileInput.value.click()
}

const triggerMaskFileInput = () => {
  maskFileInput.value.click()
}

const removeFile = () => {
  file.value = null
  if (fileInput.value) {
    fileInput.value.value = ''
  }
}

const removeMaskFile = (index) => {
  maskFiles.value.splice(index, 1)
  if (maskFiles.value.length === 0 && maskFileInput.value) {
    maskFileInput.value.value = ''
  }
}

const downloadImage = (imageSrc, filename) => {
  const link = document.createElement('a')
  link.href = imageSrc
  link.download = filename
  document.body.appendChild(link)
  link.click()
  document.body.removeChild(link)
}

const submit = async () => {
  if (props.model === 'digit') {
    // digit模式
    let fileToSend = null
    let imageBase64 = null
    if (digitMode.value === 'upload') {
      if (!file.value) return alert('请上传图片')
      fileToSend = file.value
    } else {
      // 画板转图片
      const canvas = drawCanvas.value
      imageBase64 = canvas.toDataURL('image/png')
    }
    loading.value = true
    predictResult.value = null
    try {
      const { inferDigit } = await import('../api/api')
      const result = await inferDigit({ file: fileToSend, imageBase64 })
      predictResult.value = result
    } catch (e) {
      alert('识别失败，请重试')
    } finally {
      loading.value = false
    }
    return
  }
  // 其他模型原逻辑
  if (!file.value) return alert('请上传图片')
  if (resultImg1.value) {
    URL.revokeObjectURL(resultImg1.value)
    resultImg1.value = ''
  }
  if (resultImg2.value) {
    URL.revokeObjectURL(resultImg2.value)
    resultImg2.value = ''
  }
  try {
    await clearFiles()
  } catch (error) {}
  loading.value = true
  metrics.value = null
  try {
    const result = await inferImage(props.model, file.value, maskFiles.value)
    if (result.result1) {
      resultImg1.value = result.result1
      resultImg2.value = result.result2 || ''
      if (result.miou !== undefined) {
        metrics.value = { miou: result.miou }
      }
    } else if (result.imageUrl) {
      resultImg1.value = result.imageUrl
      resultImg2.value = ''
      metrics.value = result.metrics
    } else if (result.blob) {
      const blob = new Blob([result.blob], { type: 'image/jpeg' })
      resultImg1.value = URL.createObjectURL(blob)
      resultImg2.value = ''
    }
  } catch (error) {
    alert('识别失败，请重试')
  } finally {
    loading.value = false
  }
}
</script>

<style>
.upload-panel {
  max-width: 1100px;

.tab-btn {
  padding: 8px 24px;
  border: none;
  border-radius: 6px 6px 0 0;
  background: #e3eaf2;
  color: #1976d2;
  font-weight: 600;
  font-size: 16px;
  margin-right: 2px;
  cursor: pointer;
  outline: none;
  transition: background 0.2s;
}
.tab-btn.active {
  background: #1976d2;
  color: #fff;
}
.digit-result-section {
  margin-top: 32px;
  background: #f8fafc;
  border-radius: 12px;
  padding: 24px 20px;
  box-shadow: 0 2px 8px rgba(25,118,210,0.08);
  text-align: center;
}
.prob-bar-list {
  margin-top: 18px;
  max-width: 420px;
  margin-left: auto;
  margin-right: auto;
}
.prob-bar-item {
  display: flex;
  align-items: center;
  margin-bottom: 8px;
}
.prob-label {
  width: 24px;
  font-size: 18px;
  font-weight: 600;
  color: #1976d2;
  text-align: right;
  margin-right: 8px;
}
.prob-bar-outer {
  flex: 1;
  height: 18px;
  background: #e3eaf2;
  border-radius: 9px;
  overflow: hidden;
  margin-right: 8px;
}
.prob-bar-inner {
  height: 100%;
  border-radius: 9px;
  transition: width 0.4s;
}
.prob-value {
  width: 60px;
  font-size: 15px;
  text-align: left;
  margin-left: 2px;
}

/* 胚胎预测样式 */
.embryo-input-form {
  background: #f8fafc;
  border-radius: 12px;
  padding: 24px;
  margin-bottom: 20px;
}

.form-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(200px, 1fr));
  gap: 16px;
  margin-bottom: 24px;
}

.form-group {
  display: flex;
  flex-direction: column;
}

.form-group label {
  font-size: 14px;
  font-weight: 500;
  color: #334155;
  margin-bottom: 6px;
}

.form-group input,
.form-group select {
  padding: 10px 12px;
  border: 1px solid #cbd5e1;
  border-radius: 6px;
  font-size: 14px;
  background: white;
  outline: none;
  transition: border-color 0.2s;
}

.form-group input:focus,
.form-group select:focus {
  border-color: #1976d2;
}

.embryo-result-section {
  margin-top: 24px;
  background: #f8fafc;
  border-radius: 12px;
  padding: 24px;
}

.embryo-result-section h3 {
  color: #2c3e50;
  margin: 0 0 20px 0;
  text-align: center;
  font-size: 20px;
}

.embryo-result-cards {
  display: flex;
  gap: 16px;
  justify-content: center;
}

.embryo-result-cards .result-card {
  flex: 1;
  max-width: 280px;
  margin-bottom: 0;
}

.result-card {
  background: white;
  border-radius: 8px;
  padding: 16px 20px;
  margin-bottom: 12px;
  display: flex;
  justify-content: space-between;
  align-items: center;
}

.result-label {
  font-size: 15px;
  color: #64748b;
}

.result-value {
  font-size: 18px;
  font-weight: 600;
}

.result-value.normal {
  color: #22c55e;
}

.result-value.miscarry {
  color: #ef4444;
}

.result-value.prob {
  color: #1976d2;
}

.embryo-batch-upload {
  background: #f8fafc;
  border-radius: 12px;
  padding: 24px;
  margin-bottom: 20px;
}

.embryo-batch-results {
  margin-top: 24px;
  background: white;
  border-radius: 12px;
  padding: 20px;
}

.embryo-batch-results h3 {
  color: #2c3e50;
  margin: 0 0 16px 0;
  text-align: center;
  font-size: 18px;
}

.results-table-wrapper {
  overflow-x: auto;
  max-height: 500px;
  overflow-y: auto;
}

.results-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 13px;
}

.results-table thead {
  position: sticky;
  top: 0;
  background: #f1f5f9;
  z-index: 10;
}

.results-table th {
  padding: 10px 8px;
  text-align: center;
  font-weight: 600;
  color: #334155;
  border: 1px solid #e2e8f0;
  white-space: nowrap;
}

.results-table td {
  padding: 8px;
  text-align: center;
  border: 1px solid #e2e8f0;
}

.results-table tbody tr:nth-child(even) {
  background: #f8fafc;
}

.results-table tbody tr:hover {
  background: #e0f2fe;
}

.prediction-cell {
  font-weight: 600;
  font-size: 14px;
}

.prediction-cell.normal {
  color: #22c55e;
}

.prediction-cell.miscarry {
  color: #ef4444;
}

  margin: 0 auto;
  padding: 40px 20px 0;
  width: 100%;
}

.header {
  text-align: center;
  margin-bottom: 40px;
}

.header h2 {
  color: #2c3e50;
  font-size: 28px;
  margin-bottom: 10px;
}

.description {
  color: #7f8c8d;
  font-size: 16px;
}

.upload-section {
  background: white;
  border-radius: 15px;
  padding: 40px;
  box-shadow: 0 10px 30px rgba(0, 0, 0, 0.1);
  margin-bottom: 40px;
}

.breast-upload-container {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 20px;
  margin-bottom: 30px;
}

@media (max-width: 768px) {
  .breast-upload-container {
    grid-template-columns: 1fr;
  }
}

.upload-area {
  border: 2px dashed #bdc3c7;
  border-radius: 10px;
  padding: 40px 20px;
  text-align: center;
  cursor: pointer;
  transition: all 0.3s ease;
}

.upload-area:hover {
  border-color: #3498db;
  background: rgba(52, 152, 219, 0.05);
}

.upload-icon {
  font-size: 48px;
  margin-bottom: 20px;
}

.upload-text {
  margin: 0;
  font-size: 16px;
  color: #7f8c8d;
}

.upload-hint {
  font-size: 14px;
  color: #95a5a6;
}

.file-name {
  color: #27ae60 !important;
  font-weight: 500;
  font-size: 16px !important;
}

.file-info {
  display: flex;
  align-items: center;
  justify-content: center;
  gap: 10px;
}

.file-info .file-name {
  margin: 0;
  flex: 1;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}

.delete-btn {
  background: #e74c3c;
  color: white;
  border: none;
  border-radius: 50%;
  width: 32px;
  height: 32px;
  font-size: 18px;
  cursor: pointer;
  display: flex;
  align-items: center;
  justify-content: center;
  transition: all 0.3s ease;
  flex-shrink: 0;
}

.delete-btn:hover {
  background: #c0392b;
  transform: scale(1.1);
}

.mask-files-list {
  display: flex;
  flex-direction: column;
  gap: 8px;
  width: 100%;
}

.mask-file-item {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 8px 12px;
  background: #f8f9fa;
  border-radius: 6px;
  border: 1px solid #e9ecef;
}

.mask-file-name {
  flex: 1;
  font-size: 14px;
  color: #495057;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
  margin-right: 8px;
}

.delete-btn-small {
  background: #e74c3c;
  color: white;
  border: none;
  border-radius: 50%;
  width: 24px;
  height: 24px;
  font-size: 14px;
  cursor: pointer;
  display: flex;
  align-items: center;
  justify-content: center;
  transition: all 0.3s ease;
  flex-shrink: 0;
  padding: 0;
}

.delete-btn-small:hover {
  background: #c0392b;
  transform: scale(1.1);
}

.add-more-hint {
  margin-top: 8px;
  padding: 6px;
  text-align: center;
  color: #3498db;
  font-size: 13px;
  cursor: pointer;
  transition: all 0.3s ease;
}

.add-more-hint:hover {
  background: rgba(52, 152, 219, 0.1);
  border-radius: 4px;
}

.submit-btn {
  width: 100%;
  padding: 15px;
  background: linear-gradient(45deg, #3498db, #2980b9);
  color: white;
  border: none;
  border-radius: 10px;
  font-size: 18px;
  cursor: pointer;
  transition: all 0.3s ease;
}

.submit-btn:hover:not(:disabled) {
  transform: translateY(-2px);
  box-shadow: 0 5px 15px rgba(52, 152, 219, 0.4);
}

.submit-btn:disabled {
  background: #bdc3c7;
  cursor: not-allowed;
}

.loading-spinner {
  display: inline-block;
  animation: spin 1s linear infinite;
  margin-right: 8px;
}

@keyframes spin {
  from { transform: rotate(0deg); }
  to { transform: rotate(360deg); }
}

.metrics-section {
  background: white;
  border-radius: 15px;
  padding: 30px;
  box-shadow: 0 10px 30px rgba(0, 0, 0, 0.1);
  margin-bottom: 40px;
}

.metrics-section h3 {
  color: #2c3e50;
  text-align: center;
  margin-bottom: 20px;
  font-size: 24px;
}

.metrics-card {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
  gap: 20px;
}

.metric-item {
  background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
  padding: 20px;
  border-radius: 10px;
  text-align: center;
  color: white;
}

.metric-label {
  display: block;
  font-size: 14px;
  opacity: 0.9;
  margin-bottom: 8px;
}

.metric-value {
  display: block;
  font-size: 24px;
  font-weight: bold;
}

.result-section {
  text-align: center;
}

.result-section h3 {
  color: #2c3e50;
  margin-bottom: 20px;
}

.result-cards-container {
  display: flex;
  flex-wrap: wrap;
  gap: 20px;
  justify-content: center;
  align-items: flex-start;
  width: 100%;
  padding: 0;
  margin: 0;
  box-sizing: border-box;
}

.result-card {
  background: white;
  border-radius: 15px;
  padding: 20px;
  box-shadow: 0 10px 30px rgba(0, 0, 0, 0.1);
  width: calc(50% - 10px) !important;
  flex: 0 0 auto !important;
  box-sizing: border-box;
  display: flex;
  flex-direction: column;
  align-items: flex-start;
}

.result-card h4 {
  color: #2c3e50;
  margin: 0 0 15px 0;
  font-size: 18px;
  font-weight: 500;
  width: 100%;
  text-align: center;
}

.result-card img {
  max-width: 100%;
  max-height: 500px;
  border-radius: 10px;
  display: block;
  margin: 0 auto;
  object-fit: contain;
}

.download-btn {
  margin-top: 15px;
  padding: 10px 20px;
  background: linear-gradient(45deg, #3498db, #2980b9);
  color: white;
  border: none;
  border-radius: 8px;
  font-size: 14px;
  cursor: pointer;
  transition: all 0.3s ease;
  width: 100%;
}

.download-btn:hover {
  transform: translateY(-2px);
  box-shadow: 0 4px 12px rgba(52, 152, 219, 0.4);
}

.download-btn:active {
  transform: translateY(0);
}

/* 小屏幕时自动换行 */
@media (max-width: 900px) {
  .result-card {
    width: 100% !important;
  }
}

.result-card h4 {
  color: #2c3e50;
  margin: 0 0 15px 0;
  font-size: 18px;
  font-weight: 500;
}

.result-card img {
  max-width: 100%;
  max-height: 500px;
  border-radius: 10px;
  display: block;
}
</style>
