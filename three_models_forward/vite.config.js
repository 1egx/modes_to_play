import { defineConfig } from 'vite'
import vue from '@vitejs/plugin-vue'

export default defineConfig({
  plugins: [vue()],
  build: {
    // 关闭 minify 以便调试
    minify: false,
    rollupOptions: {
      output: {
        // 确保所有模块都被包含
        preserveModules: false,
        // 手动控制代码分割
        manualChunks: undefined
      }
    }
  },
  // 优化依赖预构建
  optimizeDeps: {
    include: ['axios']
  }
})