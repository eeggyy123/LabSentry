/**
 * @file rknn_seg_model.cpp
 * @brief RKNN YOLOv8 分割模型推理核心实现
 *
 * 本文件封装了基于 RKNN NPU 的 YOLOv8 实例分割推理流程：
 * 1. 模型加载与初始化
 * 2. 图像预处理（resize、颜色转换、类型转换）
 * 3. RKNN 推理执行
 * 4. 检测头输出解析 + 分割原型图解码
 * 5. ROI-only 后处理（仅处理检测框区域）
 */

#include "rknn_cpp/rknn_seg_model.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace rknn_cpp
{

namespace
{

/**
 * @brief 将 RKNN 张量类型枚举转换为可读字符串
 */
const char * tensorTypeToString(rknn_tensor_type type)
{
  switch (type) {
    case RKNN_TENSOR_FLOAT32: return "float32";
    case RKNN_TENSOR_FLOAT16: return "float16";
    case RKNN_TENSOR_INT8:    return "int8";
    case RKNN_TENSOR_UINT8:   return "uint8";
    case RKNN_TENSOR_INT16:   return "int16";
    case RKNN_TENSOR_UINT16:  return "uint16";
    case RKNN_TENSOR_INT32:   return "int32";
    case RKNN_TENSOR_UINT32:  return "uint32";
    case RKNN_TENSOR_INT64:   return "int64";
    case RKNN_TENSOR_BOOL:    return "bool";
    default:                  return "unknown";
  }
}

/**
 * @brief 将 RKNN 张量布局枚举转换为可读字符串
 */
const char * tensorFmtToString(rknn_tensor_format fmt)
{
  switch (fmt) {
    case RKNN_TENSOR_NCHW: return "nchw";
    case RKNN_TENSOR_NHWC: return "nhwc";
    default:               return "unknown";
  }
}

/**
 * @brief 将张量维度数组格式化为 "dim0xdim1x..." 字符串
 */
std::string dimsToString(const rknn_tensor_attr & attr)
{
  std::string dims;
  for (uint32_t i = 0; i < attr.n_dims; ++i) {
    if (!dims.empty()) { dims += "x"; }
    dims += std::to_string(attr.dims[i]);
  }
  return dims;
}

/**
 * @brief 打印 RKNN 张量属性到标准输出（用于调试）
 */
void printTensorAttr(const char * label, const rknn_tensor_attr & attr)
{
  std::cout << label << "[" << attr.index << "] name=" << attr.name
            << " dims=" << dimsToString(attr)
            << " fmt=" << tensorFmtToString(attr.fmt)
            << " type=" << tensorTypeToString(attr.type)
            << " qnt_type=" << attr.qnt_type << std::endl;
}

/**
 * @brief 从文件加载 RKNN 模型二进制数据
 *
 * @param model_path RKNN 模型文件路径
 * @return 模型二进制数据
 * @throws std::runtime_error 文件打开或读取失败
 */
std::vector<uint8_t> loadModelFile(const std::string & model_path)
{
  std::ifstream file(model_path, std::ios::binary | std::ios::ate);
  if (!file) {
    throw std::runtime_error("Failed to open model file: " + model_path);
  }

  const std::streamsize size = file.tellg();
  if (size <= 0) {
    throw std::runtime_error("Model file is empty: " + model_path);
  }

  file.seekg(0, std::ios::beg);
  std::vector<uint8_t> data(static_cast<size_t>(size));
  if (!file.read(reinterpret_cast<char *>(data.data()), size)) {
    throw std::runtime_error("Failed to read model file: " + model_path);
  }
  return data;
}

/**
 * @brief 计算两个时间点之间的毫秒数
 */
template <typename Clock>
static double ms(
  const std::chrono::time_point<Clock> & start,
  const std::chrono::time_point<Clock> & end)
{
  return std::chrono::duration<double, std::milli>(end - start).count();
}

}  // namespace

// ============================================================================
// RknnSegModel 类实现
// ============================================================================

/**
 * @brief 构造函数：接收模型路径和参数配置
 *
 * @param model_path RKNN 模型文件路径
 * @param config 模型推理参数（img_size, obj_thresh, mask_thresh）
 */
RknnSegModel::RknnSegModel(const std::string & model_path, const ModelConfig & config)
: model_path_(model_path),
  config_(config)
{
}

/**
 * @brief 析构函数：释放 RKNN 上下文
 *
 * 注意：model_data_ 向量会在类销毁时自动释放，无需手动处理
 */
RknnSegModel::~RknnSegModel()
{
  if (ctx_ != 0) {
    rknn_destroy(ctx_);
  }
}

/**
 * @brief Sigmoid 激活函数
 *
 * 将网络输出的 logit 值转换为 [0, 1] 区间的概率值
 * 公式: sigmoid(x) = 1 / (1 + e^(-x))
 */
float RknnSegModel::sigmoid(float x)
{
  return 1.0f / (1.0f + std::exp(-x));
}

/**
 * @brief 整数截断函数
 *
 * 将值限制在 [min_value, max_value] 区间内
 */
int RknnSegModel::clampInt(int value, int min_value, int max_value)
{
  return std::max(min_value, std::min(max_value, value));
}

/**
 * @brief 检查 RKNN API 调用返回值
 *
 * @param ret RKNN API 返回值
 * @param what 操作描述（用于错误信息）
 * @throws std::runtime_error 返回值不为 RKNN_SUCC 时抛出异常
 */
void RknnSegModel::checkCall(int ret, const std::string & what) const
{
  if (ret != RKNN_SUCC) {
    throw std::runtime_error(what + " failed: " + std::to_string(ret));
  }
}

/**
 * @brief 初始化 RKNN 模型
 *
 * 执行以下步骤：
 * 1. 加载模型二进制数据
 * 2. 调用 rknn_init 初始化 NPU 上下文
 * 3. 查询输入/输出张量数量和属性
 * 4. 打印张量信息用于调试
 *
 * @throws std::runtime_error 模型加载或初始化失败
 */
void RknnSegModel::init()
{
  if (initialized_) {
    return;
  }

  // 打印配置参数
  std::cout << "[INFO] Model config: img_size=" << config_.img_size
            << ", obj_thresh=" << config_.obj_thresh
            << ", mask_thresh=" << config_.mask_thresh << std::endl;

  // Step 1: 加载模型文件
  model_data_ = loadModelFile(model_path_);

  // Step 2: 初始化 RKNN 上下文
  const int ret = rknn_init(&ctx_, model_data_.data(), model_data_.size(), 0, nullptr);
  if (ret != RKNN_SUCC) {
    throw std::runtime_error("rknn_init failed: " + std::to_string(ret));
  }

  // Step 3: 查询输入/输出数量
  rknn_input_output_num io_num{};
  checkCall(
    rknn_query(ctx_, RKNN_QUERY_IN_OUT_NUM, &io_num, sizeof(io_num)),
    "RKNN_QUERY_IN_OUT_NUM");
  input_attrs_.resize(io_num.n_input);
  output_attrs_.resize(io_num.n_output);

  // Step 4: 查询并打印每个输入张量的属性
  for (uint32_t i = 0; i < io_num.n_input; ++i) {
    input_attrs_[i] = {};
    input_attrs_[i].index = i;
    checkCall(
      rknn_query(ctx_, RKNN_QUERY_INPUT_ATTR, &input_attrs_[i], sizeof(rknn_tensor_attr)),
      "RKNN_QUERY_INPUT_ATTR");
    printTensorAttr("input", input_attrs_[i]);
  }

  // Step 5: 查询并打印每个输出张量的属性
  // 期望输出: outputs[0] = 检测头, outputs[1] = 分割原型
  for (uint32_t i = 0; i < io_num.n_output; ++i) {
    output_attrs_[i] = {};
    output_attrs_[i].index = i;
    checkCall(
      rknn_query(ctx_, RKNN_QUERY_OUTPUT_ATTR, &output_attrs_[i], sizeof(rknn_tensor_attr)),
      "RKNN_QUERY_OUTPUT_ATTR");
    printTensorAttr("output", output_attrs_[i]);
  }

  // Step 6: 基本合理性检查
  if (input_attrs_.empty()) {
    throw std::runtime_error("RKNN model has no inputs");
  }
  if (output_attrs_.size() < 2) {
    throw std::runtime_error("RKNN model does not expose expected det/proto outputs");
  }

  initialized_ = true;
  std::cout << "[INFO] RKNN model loaded" << std::endl;
}

/**
 * @brief 执行单张图像的分割推理
 *
 * 完整流程：
 * 1. 预处理：resize → BGR2RGB → float32 转换（无归一化）
 * 2. 设置输入张量并执行 RKNN 推理
 * 3. 解析检测头输出，选择置信度最高的单个目标
 * 4. 解码分割掩码（mask = sigmoid(coef @ proto_flat)）
 * 5. ROI-only 后处理：仅处理检测框区域，减少计算开销
 *
 * @param img OpenCV BGR 图像，任意尺寸
 * @param enable_timing 是否打印各阶段耗时
 * @return cv::Mat 与原图同尺寸的二值掩码图，前景为 255，背景为 0
 */
cv::Mat RknnSegModel::segInfer(const cv::Mat & img, bool enable_timing)
{
  if (!initialized_) {
    throw std::runtime_error("Model is not initialized");
  }
  if (img.empty()) {
    throw std::runtime_error("Input image is empty");
  }

  using Clock = std::chrono::steady_clock;
  const auto t_start = Clock::now();

  // 从配置读取参数（不再使用硬编码）
  const int img_size = config_.img_size;
  const float obj_thresh = config_.obj_thresh;
  const float mask_thresh = config_.mask_thresh;

  // 保存原图尺寸，用于最后还原掩码
  const int h0 = img.rows;
  const int w0 = img.cols;

  // ========================
  // 阶段 1: 图像预处理
  // ========================
  // 将原图直接 resize 到配置的输入尺寸（不保留宽高比）
  // 转换 BGR → RGB（模型训练时使用 RGB）
  // 转换为 float32（不除以 255，保持原始像素值）
  const auto t0 = Clock::now();
  cv::Mat resized;
  cv::resize(img, resized, cv::Size(img_size, img_size));
  cv::Mat rgb;
  cv::cvtColor(resized, rgb, cv::COLOR_BGR2RGB);
  cv::Mat input_float;
  rgb.convertTo(input_float, CV_32FC3);
  const auto t1 = Clock::now();

  // ========================
  // 阶段 2: 设置输入并执行推理
  // ========================
  // RKNN 输入配置：
  // - type: FLOAT32（与转换后的图像类型匹配）
  // - fmt: NHWC（OpenCV Mat 默认布局，避免额外的 transpose）
  const auto t2 = Clock::now();
  rknn_input input{};
  input.index = 0;
  input.buf = input_float.data;
  input.size = input_float.total() * input_float.elemSize();
  input.pass_through = 0;
  input.type = RKNN_TENSOR_FLOAT32;
  input.fmt = RKNN_TENSOR_NHWC;
  checkCall(rknn_inputs_set(ctx_, 1, &input), "rknn_inputs_set");
  checkCall(rknn_run(ctx_, nullptr), "rknn_run");
  const auto t3 = Clock::now();

  // ========================
  // 阶段 3: 获取输出张量
  // ========================
  // request float 输出（want_float=1），避免手动反量化
  std::vector<rknn_output> outputs(output_attrs_.size());
  for (auto & output : outputs) {
    output = {};
    output.want_float = 1;
  }
  checkCall(rknn_outputs_get(ctx_, outputs.size(), outputs.data(), nullptr), "rknn_outputs_get");

  cv::Mat out_mask;
  try {
    const auto t4 = Clock::now();

    // 解析检测头输出（outputs[0]）
    // 逻辑形状: [num_candidates, num_features]
    // 前 4 维: cx, cy, bw, bh（中心点坐标 + 宽高）
    // 第 5 维: objectness logit（需要 sigmoid）
    // 后续维度: mask coefficients（数量 = proto_channels）
    const auto det = prepareDetections(static_cast<const float *>(outputs[0].buf), output_attrs_[0]);

    // 解析分割原型输出（outputs[1]）
    // 逻辑形状: [proto_channels, proto_h, proto_w]
    // proto_h 和 proto_w 通常为 160 或更小的特征图尺寸
    const auto proto = prepareProto(static_cast<const float *>(outputs[1].buf), output_attrs_[1]);

    if (det.empty()) {
      throw std::runtime_error("Detection output is empty");
    }

    const int proto_channels = proto.channels;
    const int num_features = static_cast<int>(det[0].size());

    if (num_features < 5 + proto_channels) {
      throw std::runtime_error("Detection feature dimension is smaller than expected mask coeff count");
    }

    const auto t5 = Clock::now();

    // ========================
    // 阶段 4: 选择最佳检测框
    // ========================
    // 当前实现只取置信度最高的一个目标（单目标场景）
    // 遍历所有候选框，找到 objectness score 最大的那个
    const auto t6 = Clock::now();
    int best = 0;
    float best_score = -std::numeric_limits<float>::infinity();
    for (int i = 0; i < static_cast<int>(det.size()); ++i) {
      const float score = sigmoid(det[i][4]);  // 第 5 维是 objectness logit
      if (score > best_score) {
        best_score = score;
        best = i;
      }
    }

    // 如果最高置信度仍然低于阈值，直接返回全零掩码
    // 这可以过滤掉大部分误检（噪声）
    if (best_score < obj_thresh) {
      const auto now = Clock::now();
      if (enable_timing) {
        const double preprocess_ms = ms(t0, t1);
        const double inference_ms = ms(t2, t3);
        const double prepare_ms = ms(t4, t5);
        const double select_ms = ms(t6, now);
        const double total_ms = ms(t_start, now);
        const double fps = total_ms > 0.0 ? 1000.0 / total_ms : 0.0;
        std::cout << std::fixed << std::setprecision(2)
                  << "[TIME] preprocess: " << preprocess_ms << " ms | "
                  << "inference: " << inference_ms << " ms | "
                  << "prepare: " << prepare_ms << " ms | "
                  << "select: " << select_ms << " ms | "
                  << "postprocess: " << (prepare_ms + select_ms) << " ms | "
                  << "total: " << total_ms << " ms | "
                  << "FPS: " << fps << std::endl;
      }
      rknn_outputs_release(ctx_, outputs.size(), outputs.data());
      return cv::Mat::zeros(h0, w0, CV_8UC1);
    }

    // 提取最佳检测框的坐标和掩码系数
    const float cx = det[best][0];       // 中心点 x（img_size 坐标系）
    const float cy = det[best][1];       // 中心点 y
    const float bw = det[best][2];      // 边框宽度
    const float bh = det[best][3];      // 边框高度
    std::vector<float> coef(proto_channels);
    std::copy(det[best].begin() + 5, det[best].begin() + 5 + proto_channels, coef.begin());
    const auto t7 = Clock::now();

    // ========================
    // 阶段 5: 解码分割掩码
    // ========================
    // 掩码计算公式: mask = sigmoid(coef @ proto_flat)
    // proto 可以理解为 C 张"基础掩码模板"，每个通道是一张模板
    // coef 是当前目标对这些模板的线性组合权重
    // 不同目标共享同一组 proto，但每个目标有自己的一组 coef
    std::vector<float> mask(proto.height * proto.width, 0.0f);
    for (int hw = 0; hw < proto.height * proto.width; ++hw) {
      float value = 0.0f;
      for (int c = 0; c < proto.channels; ++c) {
        value += coef[c] * proto.data[c * proto.height * proto.width + hw];
      }
      mask[hw] = sigmoid(value);  // 压缩到 [0, 1] 概率
    }
    const auto t8 = Clock::now();

    // ========================
    // 阶段 6: ROI-only 后处理
    // ========================
    // 不对整张 mask 进行 resize，只处理检测框对应的区域
    // 这样可以显著减少大尺寸浮点图 resize 和阈值化的计算开销

    // 计算检测框在 img_size 坐标系中的边界（cxcywh → xyxy）
    const auto t9 = Clock::now();
    int x1 = static_cast<int>(cx - bw / 2.0f);
    int y1 = static_cast<int>(cy - bh / 2.0f);
    int x2 = static_cast<int>(cx + bw / 2.0f);
    int y2 = static_cast<int>(cy + bh / 2.0f);

    // 截断到 [0, img_size] 区间
    x1 = clampInt(x1, 0, img_size);
    y1 = clampInt(y1, 0, img_size);
    x2 = clampInt(x2, 0, img_size);
    y2 = clampInt(y2, 0, img_size);

    // 如果检测框非法，返回全零掩码
    if (x2 <= x1 || y2 <= y1) {
      const auto now = Clock::now();
      if (enable_timing) {
        const double preprocess_ms = ms(t0, t1);
        const double inference_ms = ms(t2, t3);
        const double prepare_ms = ms(t4, t5);
        const double select_ms = ms(t6, t7);
        const double decode_ms = ms(t7, t8);
        const double roi_setup_ms = ms(t9, now);
        const double postprocess_ms = ms(t4, now);
        const double total_ms = ms(t_start, now);
        const double fps = total_ms > 0.0 ? 1000.0 / total_ms : 0.0;
        std::cout << std::fixed << std::setprecision(2)
                  << "[TIME] preprocess: " << preprocess_ms << " ms | "
                  << "inference: " << inference_ms << " ms | "
                  << "prepare: " << prepare_ms << " ms | "
                  << "select: " << select_ms << " ms | "
                  << "decode: " << decode_ms << " ms | "
                  << "roi_setup: " << roi_setup_ms << " ms | "
                  << "postprocess: " << postprocess_ms << " ms | "
                  << "total: " << total_ms << " ms | "
                  << "FPS: " << fps << std::endl;
      }
      rknn_outputs_release(ctx_, outputs.size(), outputs.data());
      return cv::Mat::zeros(h0, w0, CV_8UC1);
    }

    // 将 img_size 坐标系中的检测框映射到 proto 坐标系
    // 使用 floor 处理最小边界，ceil 处理最大边界，确保覆盖完整区域
    const int px1 = clampInt(
      static_cast<int>(std::floor(static_cast<float>(x1) * proto.width / img_size)),
      0, proto.width);
    const int py1 = clampInt(
      static_cast<int>(std::floor(static_cast<float>(y1) * proto.height / img_size)),
      0, proto.height);
    const int px2 = clampInt(
      static_cast<int>(std::ceil(static_cast<float>(x2) * proto.width / img_size)),
      0, proto.width);
    const int py2 = clampInt(
      static_cast<int>(std::ceil(static_cast<float>(y2) * proto.height / img_size)),
      0, proto.height);
    const auto t10 = Clock::now();

    // 如果 proto ROI 非法，返回全零掩码
    if (px2 <= px1 || py2 <= py1) {
      const auto now = Clock::now();
      if (enable_timing) {
        const double preprocess_ms = ms(t0, t1);
        const double inference_ms = ms(t2, t3);
        const double prepare_ms = ms(t4, t5);
        const double select_ms = ms(t6, t7);
        const double decode_ms = ms(t7, t8);
        const double roi_setup_ms = ms(t9, now);
        const double postprocess_ms = ms(t4, now);
        const double total_ms = ms(t_start, now);
        const double fps = total_ms > 0.0 ? 1000.0 / total_ms : 0.0;
        std::cout << std::fixed << std::setprecision(2)
                  << "[TIME] preprocess: " << preprocess_ms << " ms | "
                  << "inference: " << inference_ms << " ms | "
                  << "prepare: " << prepare_ms << " ms | "
                  << "select: " << select_ms << " ms | "
                  << "decode: " << decode_ms << " ms | "
                  << "roi_setup: " << roi_setup_ms << " ms | "
                  << "postprocess: " << postprocess_ms << " ms | "
                  << "total: " << total_ms << " ms | "
                  << "FPS: " << fps << std::endl;
      }
      rknn_outputs_release(ctx_, outputs.size(), outputs.data());
      return cv::Mat::zeros(h0, w0, CV_8UC1);
    }

    // 裁剪 proto 中对应检测框的区域
    cv::Mat mask_mat(proto.height, proto.width, CV_32FC1, mask.data());
    cv::Mat roi_mask = mask_mat(cv::Range(py1, py2), cv::Range(px1, px2)).clone();
    const auto t11 = Clock::now();

    // 将检测框映射到原图坐标系
    const int ox1 = clampInt(
      static_cast<int>(std::floor(static_cast<float>(x1) * w0 / img_size)),
      0, w0);
    const int oy1 = clampInt(
      static_cast<int>(std::floor(static_cast<float>(y1) * h0 / img_size)),
      0, h0);
    const int ox2 = clampInt(
      static_cast<int>(std::ceil(static_cast<float>(x2) * w0 / img_size)),
      0, w0);
    const int oy2 = clampInt(
      static_cast<int>(std::ceil(static_cast<float>(y2) * h0 / img_size)),
      0, h0);

    // 创建输出掩码并填充
    out_mask = cv::Mat::zeros(h0, w0, CV_8UC1);
    Clock::time_point t12 = t11;
    if (ox2 > ox1 && oy2 > oy1) {
      // 先用线性插值 resize（在浮点概率图上操作，边缘更平滑）
      cv::resize(roi_mask, roi_mask, cv::Size(ox2 - ox1, oy2 - oy1), 0.0, 0.0, cv::INTER_LINEAR);
      t12 = Clock::now();
      // 然后阈值化得到二值图（使用配置的阈值）
      cv::Mat roi_binary;
      cv::threshold(roi_mask, roi_binary, mask_thresh, 255.0, cv::THRESH_BINARY);
      roi_binary.convertTo(roi_binary, CV_8UC1);
      // 将二值 ROI 复制到输出掩码的对应位置
      roi_binary.copyTo(out_mask(cv::Range(oy1, oy2), cv::Range(ox1, ox2)));
    }
    const auto t13 = Clock::now();

    // 打印各阶段耗时
    if (enable_timing) {
      const double preprocess_ms = ms(t0, t1);
      const double inference_ms = ms(t2, t3);
      const double prepare_ms = ms(t4, t5);
      const double select_ms = ms(t6, t7);
      const double decode_ms = ms(t7, t8);
      const double roi_setup_ms = ms(t9, t10);
      const double roi_slice_ms = ms(t10, t11);
      const double threshold_ms = ms(t11, t12);
      const double resize_to_original_ms = ms(t12, t13);
      const double postprocess_ms = ms(t4, t13);
      const double total_ms = ms(t_start, t13);
      const double fps = total_ms > 0.0 ? 1000.0 / total_ms : 0.0;
      std::cout << std::fixed << std::setprecision(2)
                << "[TIME] preprocess: " << preprocess_ms << " ms | "
                << "inference: " << inference_ms << " ms | "
                << "prepare: " << prepare_ms << " ms | "
                << "select: " << select_ms << " ms | "
                << "decode: " << decode_ms << " ms | "
                << "roi_setup: " << roi_setup_ms << " ms | "
                << "roi_slice: " << roi_slice_ms << " ms | "
                << "threshold: " << threshold_ms << " ms | "
                << "resize_to_original: " << resize_to_original_ms << " ms | "
                << "postprocess: " << postprocess_ms << " ms | "
                << "total: " << total_ms << " ms | "
                << "FPS: " << fps << std::endl;
    }
  } catch (...) {
    rknn_outputs_release(ctx_, outputs.size(), outputs.data());
    throw;
  }

  rknn_outputs_release(ctx_, outputs.size(), outputs.data());
  return out_mask;
}

// ============================================================================
// 私有方法：张量解析
// ============================================================================

/**
 * @brief 将原始检测头输出缓冲区解析为逻辑形状 [num_candidates, num_features]
 *
 * RKNN 输出的原始形状可能是：
 * - [1, num_features, num_candidates]（NCHW 风格，需要转置）
 * - [1, num_candidates, num_features]（NHWC 风格，直接使用）
 *
 * 本函数会自动推断并进行必要的转置
 */
RknnSegModel::DetectionMatrix RknnSegModel::prepareDetections(
  const float * data,
  const rknn_tensor_attr & attr) const
{
  if (attr.n_dims < 2) {
    throw std::runtime_error("Detection tensor has fewer than 2 dims");
  }

  // 去掉 batch 维（通常为 1）
  std::vector<uint32_t> dims(attr.dims, attr.dims + attr.n_dims);
  while (!dims.empty() && dims.front() == 1) {
    dims.erase(dims.begin());
  }
  if (dims.size() != 2) {
    throw std::runtime_error("Detection tensor shape is not 2D after dropping batch dim");
  }

  const int dim0 = static_cast<int>(dims[0]);
  const int dim1 = static_cast<int>(dims[1]);
  const int proto_channels = inferProtoChannels(output_attrs_[1]);

  DetectionMatrix det;

  // 根据特征维度大小推断张量方向
  // 如果 dim0 >= 5 + proto_channels，说明 dim0 是特征维度，需要转置
  if (dim0 >= 5 + proto_channels) {
    det.assign(dim1, std::vector<float>(dim0));
    for (int feature = 0; feature < dim0; ++feature) {
      for (int candidate = 0; candidate < dim1; ++candidate) {
        det[candidate][feature] = data[feature * dim1 + candidate];
      }
    }
  } else if (dim1 >= 5 + proto_channels) {
    // 否则 dim1 是特征维度，直接读取
    det.assign(dim0, std::vector<float>(dim1));
    for (int candidate = 0; candidate < dim0; ++candidate) {
      for (int feature = 0; feature < dim1; ++feature) {
        det[candidate][feature] = data[candidate * dim1 + feature];
      }
    }
  } else {
    throw std::runtime_error("Cannot infer detection tensor orientation");
  }
  return det;
}

/**
 * @brief 将原始分割原型输出缓冲区解析为逻辑形状 [C, proto_h, proto_w]
 *
 * RKNN 输出的原始形状可能是：
 * - [1, C, H, W]（NCHW 风格）
 * - [1, H, W, C]（NHWC 风格，需要重新排列）
 *
 * 本函数会自动处理布局差异并统一为 NCHW 风格的内存布局
 */
OutputTensorView RknnSegModel::prepareProto(
  const float * data,
  const rknn_tensor_attr & attr) const
{
  if (attr.n_dims < 3) {
    throw std::runtime_error("Proto tensor has fewer than 3 dims");
  }

  // 去掉 batch 维
  std::vector<uint32_t> dims(attr.dims, attr.dims + attr.n_dims);
  while (!dims.empty() && dims.front() == 1) {
    dims.erase(dims.begin());
  }
  if (dims.size() != 3) {
    throw std::runtime_error("Proto tensor shape is not 3D after dropping batch dim");
  }

  OutputTensorView proto;

  // 根据 fmt 标记和维度相对大小判断布局
  if (attr.fmt == RKNN_TENSOR_NCHW || dims[0] <= dims[1]) {
    // 已经是 NCHW 或第一维较小（通道维通常较小）
    proto.channels = static_cast<int>(dims[0]);
    proto.height = static_cast<int>(dims[1]);
    proto.width = static_cast<int>(dims[2]);
    proto_storage_.assign(data, data + static_cast<size_t>(proto.channels) * proto.height * proto.width);
  } else {
    // NHWC 布局，需要转换为 NCHW
    const int height = static_cast<int>(dims[0]);
    const int width = static_cast<int>(dims[1]);
    const int channels = static_cast<int>(dims[2]);
    proto_storage_.assign(static_cast<size_t>(channels) * height * width, 0.0f);

    // 执行 HWC → CHW 的重排
    for (int h = 0; h < height; ++h) {
      for (int w = 0; w < width; ++w) {
        for (int c = 0; c < channels; ++c) {
          // NHWC: data[h*w*channels + w*channels + c]
          // NCHW: storage[c*height*width + h*width + w]
          proto_storage_[c * height * width + h * width + w] = data[(h * width + w) * channels + c];
        }
      }
    }
    proto.channels = channels;
    proto.height = height;
    proto.width = width;
  }
  proto.data = proto_storage_.data();
  return proto;
}

/**
 * @brief 推断分割原型的通道数
 *
 * 通道数 = 检测头特征数 - 5（前 5 维是 bbox + objectness）
 */
int RknnSegModel::inferProtoChannels(const rknn_tensor_attr & attr) const
{
  std::vector<uint32_t> dims(attr.dims, attr.dims + attr.n_dims);
  while (!dims.empty() && dims.front() == 1) {
    dims.erase(dims.begin());
  }
  if (dims.size() != 3) {
    throw std::runtime_error("Proto tensor shape is not 3D after dropping batch dim");
  }
  if (attr.fmt == RKNN_TENSOR_NCHW || dims[0] <= dims[1]) {
    return static_cast<int>(dims[0]);
  }
  return static_cast<int>(dims[2]);
}

}  // namespace rknn_cpp