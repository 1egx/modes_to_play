<template>
  <div class="container">
    <Sidebar 
      @selectModel="handleSelectModel"
    />

    <div class="main">
      <UploadPanel :model="currentModel" />
    </div>
  </div>
</template>

<script setup>
import { ref } from 'vue'
import Sidebar from './components/Sidebar.vue'
import UploadPanel from './components/UploadPanel.vue'

const currentModel = ref('digit')

const handleSelectModel = (model) => {
  currentModel.value = model
}
</script>

<style scoped>
.container {
  display: flex;
  height: 100vh;
  background: #ffffff;
  font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
}

.main {
  flex: 1;
  height: 100%;
  overflow-y: auto;
}
</style>