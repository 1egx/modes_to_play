<template>
  <div class="sidebar">
    <div class="logo">
      <h3>模型平台</h3>
    </div>

    <div class="menu">
      <h4>选择模型</h4>
      <button @click="$emit('selectModel', 'digit')" class="model-btn">
        手写数字识别
      </button>
      <button @click="$emit('selectModel', 'embryo')" class="model-btn">
        胚胎检测
      </button>
      <button @click="$emit('selectModel', 'breast')" class="model-btn">
        乳腺B超
      </button>
    </div>
  </div>
</template>

<style scoped>
.sidebar {
  width: 280px;
  background: linear-gradient(180deg, #2c3e50 0%, #34495e 100%);
  color: white;
  padding: 30px 20px;
  box-shadow: 5px 0 15px rgba(0, 0, 0, 0.2);
  display: flex;
  flex-direction: column;
}

.logo h3 {
  margin: 0 0 40px 0;
  font-size: 24px;
  font-weight: 600;
  text-align: center;
  color: #ecf0f1;
}

.menu h4 {
  margin: 0 0 20px 0;
  font-size: 16px;
  font-weight: 500;
  color: #bdc3c7;
  text-transform: uppercase;
  letter-spacing: 1px;
}

.model-btn, .admin-btn {
  width: 100%;
  margin: 8px 0;
  padding: 15px 20px;
  background: rgba(255, 255, 255, 0.1);
  border: none;
  border-radius: 10px;
  color: white;
  font-size: 16px;
  cursor: pointer;
  transition: all 0.3s ease;
  display: flex;
  align-items: center;
  justify-content: center;
  text-align: center;
}

.model-btn:hover, .admin-btn:hover {
  background: rgba(255, 255, 255, 0.2);
  transform: translateX(5px);
  box-shadow: 0 5px 15px rgba(0, 0, 0, 0.2);
}

.icon {
  margin-right: 8px;
  font-size: 18px;
}

.admin-section {
  margin-top: auto;
  padding-top: 20px;
  border-top: 1px solid rgba(255, 255, 255, 0.2);
}

.admin-btn {
  background: linear-gradient(45deg, #e74c3c, #c0392b);
}

.admin-btn:hover {
  background: linear-gradient(45deg, #c0392b, #a93226);
}
</style>