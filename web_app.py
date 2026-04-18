"""
道路病害检测系统 - 国奖级完整版
功能：多图片/实时检测、历史记录、结果导出、统计图表
基于 YOLOv11l + CBAM 模型
"""

import streamlit as st
import numpy as np
from PIL import Image
import pandas as pd
import cv2
import os
import json
import time
from datetime import datetime
import plotly.express as px
import plotly.graph_objects as go
from ultralytics import YOLO
import torch
import torch.nn as nn

# ------------------ 页面配置 ------------------
st.set_page_config(
    page_title="道路病害智能检测系统",
    page_icon="🛣️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ------------------ 自定义样式 ------------------
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        text-align: center;
    }
    .metric-card {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
        padding: 1rem;
        border-radius: 10px;
        text-align: center;
    }
    .success-badge {
        background-color: #28a745;
        color: white;
        padding: 0.2rem 0.5rem;
        border-radius: 20px;
        font-size: 0.8rem;
    }
    .warning-badge {
        background-color: #ffc107;
        color: black;
        padding: 0.2rem 0.5rem;
        border-radius: 20px;
        font-size: 0.8rem;
    }
</style>
""", unsafe_allow_html=True)


# ------------------ CBAM 模块定义 ------------------
class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        out = avg_out + max_out
        return self.sigmoid(out) * x


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        out = torch.cat([avg_out, max_out], dim=1)
        out = self.conv(out)
        return self.sigmoid(out) * x


class CBAM(nn.Module):
    def __init__(self, channels, reduction=16, kernel_size=7):
        super().__init__()
        self.channel_attention = ChannelAttention(channels, reduction)
        self.spatial_attention = SpatialAttention(kernel_size)

    def forward(self, x):
        x = self.channel_attention(x)
        x = self.spatial_attention(x)
        return x


# 注册 CBAM
from ultralytics.nn import modules
import ultralytics.nn.tasks as tasks

modules.__dict__['CBAM'] = CBAM
tasks.__dict__['CBAM'] = CBAM
modules.CBAM = CBAM
tasks.CBAM = CBAM

# ------------------ 病害类别 ------------------
CATEGORIES = {
    "crack": "裂缝",
    "damage": "路面破损",
    "pothole": "坑槽",
    "pothole_water": "积水坑槽",
    "pothole_water_m": "多积水坑槽"
}

# ------------------ 初始化 session 状态 ------------------
if 'history' not in st.session_state:
    st.session_state.history = []
if 'detection_count' not in st.session_state:
    st.session_state.detection_count = 0


# ------------------ 加载模型 ------------------
@st.cache_resource
def load_model():
    # ⚠️ 请修改为您的 best.pt 实际路径
    model_path = r".\best.pt"

    if os.path.exists(model_path):
        return YOLO(model_path)
    else:
        # 尝试其他路径
        alt_paths = [
            r".\best.pt",
        ]
        for path in alt_paths:
            if os.path.exists(path):
                return YOLO(path)
        st.error("模型文件不存在，请检查路径")
        return None

# ⭐ 加载模型
model = load_model()

# ⭐ 如果模型加载失败，停止运行
if model is None:
    st.stop()


# ------------------ 保存检测结果 ------------------
def save_detection_result(image_name, detections, inference_time):
    record = {
        "id": len(st.session_state.history) + 1,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "image_name": image_name,
        "detection_count": len(detections),
        "detections": detections,
        "inference_time": f"{inference_time:.3f}s"
    }
    st.session_state.history.append(record)
    return record


# ------------------ 导出结果 ------------------
def export_results(format_type):
    if len(st.session_state.history) == 0:
        st.warning("暂无检测记录可导出")
        return None

    data = []
    for record in st.session_state.history:
        for det in record['detections']:
            # 兼容不同的字段名
            category = det.get('类别', det.get('类别编码', '未知'))
            confidence = det.get('置信度', det.get('置信度百分比', '未知'))

            data.append({
                "时间": record['timestamp'],
                "图片名称": record['image_name'],
                "病害类别": category,
                "置信度": confidence
            })

    df = pd.DataFrame(data)

    if format_type == "CSV":
        return df.to_csv(index=False, encoding='utf-8-sig').encode('utf-8-sig')

    elif format_type == "Excel":
        try:
            from io import BytesIO
            output = BytesIO()
            with pd.ExcelWriter(output, engine='openpyxl') as writer:
                df.to_excel(writer, index=False, sheet_name='检测结果')
            return output.getvalue()
        except Exception as e:
            st.error(f"Excel 导出失败: {e}")
            return None

    elif format_type == "JSON":
        return json.dumps(st.session_state.history, ensure_ascii=False, indent=2).encode('utf-8')

    return None


# ------------------ 处理图片检测 ------------------
def process_image(image, conf_threshold, iou_threshold):
    global model
    start_time = time.time()
    results = model(image, conf=conf_threshold, iou=iou_threshold)
    inference_time = time.time() - start_time
    result = results[0]

    detections = []
    if len(result.boxes) > 0:
        for box in result.boxes:
            cls_id = int(box.cls[0])
            cls_name = result.names[cls_id]
            conf = float(box.conf[0])
            detections.append({
                "类别": CATEGORIES.get(cls_name, cls_name),
                "类别编码": cls_name,
                "置信度": conf,
                "置信度百分比": f"{conf * 100:.1f}%"
            })

    annotated_img = result.plot()
    return annotated_img, detections, inference_time


# ------------------ 处理视频帧 ------------------
def process_video_frame(frame, conf_threshold, iou_threshold):
    global model
    results = model(frame, conf=conf_threshold, iou=iou_threshold)
    return results[0].plot()


# ------------------ 主界面 ------------------
st.markdown(
    '<div class="main-header"><h1>🛣️ 道路路面病害智能检测系统</h1><p>基于 YOLOv11l + CBAM 注意力机制 | 道路病害检测与智能分析平台</p></div>',
    unsafe_allow_html=True)

# ------------------ 侧边栏 ------------------
with st.sidebar:
    st.image("https://img.icons8.com/color/96/road.png", width=80)
    st.markdown("## ⚙️ 检测参数")

    conf_threshold = st.slider("🎯 置信度阈值", 0.0, 1.0, 0.25, 0.05, help="高于此阈值的检测结果才会显示")
    iou_threshold = st.slider("📦 IoU 阈值", 0.0, 1.0, 0.45, 0.05, help="非极大值抑制的交并比阈值")

    st.markdown("---")
    st.markdown("## 📊 统计信息")

    total_detections = sum([len(r['detections']) for r in st.session_state.history])
    st.metric("总检测次数", st.session_state.detection_count)
    st.metric("总检测病害数", total_detections)

    st.markdown("---")
    st.markdown("## 📋 病害类别")
    for code, name in CATEGORIES.items():
        st.markdown(f"- **{code}**: {name}")

    st.markdown("---")
    st.markdown("## ℹ️ 系统信息")
    st.info(f"模型: YOLOv11l + CBAM\n输入尺寸: 640×640\n验证集 mAP50: 0.9856\n设备: GPU (CUDA)")

# ------------------ 主内容区 - 标签页 ------------------
tab1, tab2, tab3, tab4 = st.tabs(["📸 图片检测", "📹 实时摄像头", "📜 检测历史", "📊 统计分析"])

# ==================== 标签页1：图片检测 ====================
with tab1:
    st.markdown("### 📸 批量图片检测")
    st.markdown("支持 JPG、PNG、BMP 格式，可一次性选择多张图片")

    uploaded_files = st.file_uploader(
        "选择图片文件（可多选）",
        type=['jpg', 'jpeg', 'png', 'bmp'],
        accept_multiple_files=True,
        key="image_uploader"
    )

    col1, col2 = st.columns(2)
    with col1:
        if st.button("🚀 开始批量检测", type="primary", use_container_width=True):
            if uploaded_files:
                progress_bar = st.progress(0)
                status_text = st.empty()

                for idx, uploaded_file in enumerate(uploaded_files):
                    status_text.text(f"正在处理: {uploaded_file.name} ({idx + 1}/{len(uploaded_files)})")

                    image = Image.open(uploaded_file)
                    annotated_img, detections, inference_time = process_image(
                        image, conf_threshold, iou_threshold
                    )

                    # 保存记录
                    save_detection_result(uploaded_file.name, detections, inference_time)
                    st.session_state.detection_count += 1

                    # 显示结果
                    with st.expander(f"📷 {uploaded_file.name} - 检测到 {len(detections)} 个病害", expanded=(idx == 0)):
                        col_img1, col_img2 = st.columns(2)
                        with col_img1:
                            st.image(image, caption="原图", use_container_width=True)
                        with col_img2:
                            st.image(annotated_img, caption="检测结果", use_container_width=True)

                        if detections:
                            st.dataframe(pd.DataFrame(detections), use_container_width=True)
                            st.caption(f"⏱️ 推理时间: {inference_time:.3f} 秒")
                        else:
                            st.info("未检测到病害")

                    progress_bar.progress((idx + 1) / len(uploaded_files))

                status_text.text("✅ 所有图片处理完成！")
                st.balloons()
                st.success(f"✅ 成功处理 {len(uploaded_files)} 张图片")
            else:
                st.warning("请先选择图片文件")

    with col2:
        # 批量导出
        if st.button("💾 导出所有检测结果", use_container_width=True):
            export_data = export_results("CSV")
            if export_data:
                st.download_button(
                    label="📥 下载 CSV 文件",
                    data=export_data,
                    file_name=f"detection_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                    mime="text/csv"
                )

# ==================== 标签页2：实时摄像头 ====================
with tab2:
    st.markdown("### 📹 实时摄像头检测")

    # 摄像头选择
    camera_source = st.selectbox("选择摄像头", ["内置摄像头 (0)", "外接摄像头 (1)"])
    camera_idx = 0 if "内置" in camera_source else 1

    run_camera = st.checkbox("开启摄像头", value=False)

    if run_camera:
        # 使用 DirectShow 后端（Windows 更稳定）
        cap = cv2.VideoCapture(camera_idx, cv2.CAP_DSHOW)

        if not cap.isOpened():
            st.error(f"无法打开摄像头，请检查设备连接")
        else:
            st.success(f"✅ 摄像头已开启")
            frame_placeholder = st.empty()
            stop_button = st.button("⏹️ 停止检测")

            while run_camera and not stop_button:
                ret, frame = cap.read()
                if not ret:
                    st.warning("摄像头读取失败")
                    break

                # 处理帧
                processed_frame = process_video_frame(frame, conf_threshold, iou_threshold)
                frame_placeholder.image(processed_frame, channels="BGR", use_container_width=True)

                time.sleep(0.03)

            cap.release()
            st.info("摄像头已关闭")

# ==================== 标签页3：检测历史 ====================
with tab3:
    st.markdown("### 📜 检测历史记录")

    if len(st.session_state.history) == 0:
        st.info("暂无检测记录，请先在图片检测中进行检测")
    else:
        # 历史记录表格
        history_df = pd.DataFrame([{
            "ID": r['id'],
            "时间": r['timestamp'],
            "图片名称": r['image_name'],
            "检测数量": r['detection_count'],
            "推理时间": r['inference_time']
        } for r in st.session_state.history])

        st.dataframe(history_df, use_container_width=True)

        col1, col2 = st.columns(2)
        with col1:
            if st.button("🗑️ 清空历史记录"):
                st.session_state.history = []
                st.session_state.detection_count = 0
                st.rerun()

        with col2:
            export_format = st.selectbox("导出格式", ["CSV", "Excel", "JSON"])
            if st.button("📥 导出历史记录"):
                export_data = export_results(export_format)
                if export_data:
                    ext = export_format.lower()
                    st.download_button(
                        label=f"下载 {export_format} 文件",
                        data=export_data,
                        file_name=f"detection_history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.{ext}",
                        mime="application/octet-stream"
                    )

# ==================== 标签页4：统计分析 ====================
with tab4:
    st.markdown("### 📊 检测数据统计分析")

    if len(st.session_state.history) == 0:
        st.info("暂无检测数据，请先进行检测")
    else:
        # 统计各类别出现次数
        category_counts = {}
        for record in st.session_state.history:
            for det in record['detections']:
                cat = det['类别']
                category_counts[cat] = category_counts.get(cat, 0) + 1

        if category_counts:
            # 饼图
            fig_pie = px.pie(
                values=list(category_counts.values()),
                names=list(category_counts.keys()),
                title="病害类别分布",
                color_discrete_sequence=px.colors.qualitative.Set3
            )
            st.plotly_chart(fig_pie, use_container_width=True)

            # 柱状图
            df_counts = pd.DataFrame({
                '病害类别': list(category_counts.keys()),
                '检测次数': list(category_counts.values())
            }).sort_values('检测次数', ascending=False)

            fig_bar = px.bar(
                df_counts,
                x='病害类别',
                y='检测次数',
                title="各类别检测次数统计",
                color='检测次数',
                color_continuous_scale='Viridis'
            )
            st.plotly_chart(fig_bar, use_container_width=True)

            # 检测趋势图
            daily_counts = {}
            for record in st.session_state.history:
                date = record['timestamp'][:10]
                daily_counts[date] = daily_counts.get(date, 0) + record['detection_count']

            if daily_counts:
                df_trend = pd.DataFrame({
                    '日期': list(daily_counts.keys()),
                    '检测数量': list(daily_counts.values())
                })
                fig_line = px.line(
                    df_trend,
                    x='日期',
                    y='检测数量',
                    title="检测数量趋势",
                    markers=True
                )
                st.plotly_chart(fig_line, use_container_width=True)
        else:
            st.info("暂无检测数据")

# ------------------ 页脚 ------------------
st.markdown("---")
st.markdown(
    '<div style="text-align: center; color: #666; padding: 1rem;">'
    '🛣️ 道路路面病害智能检测系统 | 基于 YOLOv11l + CBAM '
    '</div>',
    unsafe_allow_html=True
)