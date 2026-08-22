/**
 * @file rknn_seg_model.hpp
 * @brief RKNN YOLOv8 分割模型推理类的声明
 *
 * RknnSegModel 封装了 RKNN NPU 上的 YOLOv8-seg 推理流程：
 * - 模型加载与初始化（单次 init，复用 context）
 * - 图像预处理 → RKNN 推理 → 检测头+原型图解码 → ROI 后处理
 * - 输出与原图同尺寸的二值掩码（uint8，0/255）
 */

#ifndef RKNN_CPP__RKNN_SEG_MODEL_HPP_
#define RKNN_CPP__RKNN_SEG_MODEL_HPP_

#include <rknn_api.h>

#include <opencv2/opencv.hpp>

#include <memory>
#include <string>
#include <vector>

namespace rknn_cpp
{

/**
 * @brief 分割原型张量的视图
 *
 * 统一为逻辑形状 [C, H, W]（NCHW）的内存布局
 * 无论 RKNN 输出是 NCHW 还是 NHWC，都通过 prepareProto 转换为此视图
 */
struct OutputTensorView
{
  const float * data = nullptr;  ///< 指向 NCHW 排列的浮点数据
  int channels = 0;              ///< 通道数（通常 32）
  int height = 0;                ///< 特征图高度（通常 160）
  int width = 0;                 ///< 特征图宽度（通常 160）
};

/**
 * @brief 模型推理参数配置
 *
 * 用于在初始化时传入可配置的超参数
 */
struct ModelConfig
{
  int img_size = 640;           ///< 模型输入尺寸（宽高相同）
  float obj_thresh = 0.25f;     ///< 目标置信度阈值，低于此值返回全零掩码
  float mask_thresh = 0.5f;     ///< 掩码二值化阈值
};

/**
 * @class RknnSegModel
 * @brief RKNN YOLOv8-seg 分割推理模型
 *
 * 典型用法：
 * @code
 *   rknn_cpp::ModelConfig config;
 *   config.img_size = 640;
 *   config.obj_thresh = 0.75f;  // 高阈值过滤噪声
 *   config.mask_thresh = 0.5f;
 *   rknn_cpp::RknnSegModel model("/path/to/model.rknn", config);
 *   model.init();  // 只需调用一次
 *   cv::Mat mask = model.segInfer(bgr_image, true);  // 返回二值掩码
 * @endcode
 */
class RknnSegModel
{
public:
  /**
   * @brief 构造函数
   * @param model_path RKNN 模型文件路径
   * @param config 模型推理参数配置
   */
  explicit RknnSegModel(const std::string & model_path, const ModelConfig & config = ModelConfig());
  ~RknnSegModel();

  RknnSegModel(const RknnSegModel &) = delete;
  RknnSegModel & operator=(const RknnSegModel &) = delete;

  /**
   * @brief 初始化模型（加载 .rknn 文件，查询输入/输出属性）
   * 重复调用是安全的（幂等）
   */
  void init();

  /**
   * @brief 执行单张图像的分割推理
   * @param img OpenCV BGR 图像，任意尺寸
   * @param enable_timing 是否打印各阶段耗时
   * @return 与原图同尺寸的二值掩码，前景=255，背景=0
   */
  cv::Mat segInfer(const cv::Mat & img, bool enable_timing = false);

private:
  using DetectionMatrix = std::vector<std::vector<float>>;

  static int clampInt(int value, int min_value, int max_value);
  static float sigmoid(float x);

  void checkCall(int ret, const std::string & what) const;

  /// 将检测头原始输出解析为 [num_candidates, num_features]
  DetectionMatrix prepareDetections(const float * data, const rknn_tensor_attr & attr) const;

  /// 将分割原型原始输出解析为 NCHW 布局的 OutputTensorView
  OutputTensorView prepareProto(const float * data, const rknn_tensor_attr & attr) const;

  /// 推断分割原型的通道数
  int inferProtoChannels(const rknn_tensor_attr & attr) const;

  std::string model_path_;               ///< 模型文件路径
  rknn_context ctx_ = 0;                 ///< RKNN 上下文句柄
  bool initialized_ = false;             ///< 是否已初始化
  std::vector<uint8_t> model_data_;      ///< 模型二进制数据（init 后常驻内存）
  std::vector<rknn_tensor_attr> input_attrs_;   ///< 输入张量属性
  std::vector<rknn_tensor_attr> output_attrs_;  ///< 输出张量属性
  mutable std::vector<float> proto_storage_;    ///< 原型数据的内部存储（可能经过 HWC→CHW 转换）

  ModelConfig config_;                   ///< 模型推理参数
};

}  // namespace rknn_cpp

#endif  // RKNN_CPP__RKNN_SEG_MODEL_HPP_