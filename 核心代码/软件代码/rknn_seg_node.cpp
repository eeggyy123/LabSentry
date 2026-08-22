/**
 * @file rknn_seg_node.cpp
 * @brief ROS2 节点：订阅图像话题，发布分割掩码
 *
 * 功能：
 * - 订阅原始图像（sensor_msgs/msg/Image，BGR8）
 * - 调用 RKNN 模型推理
 * - 发布二值掩码（sensor_msgs/msg/Image，MONO8）
 * - 可选：实时显示预览窗口
 *
 * 参数（通过 declare_parameter 声明，可在 launch 文件中传入）：
 * - model_path: RKNN 模型文件路径
 * - img_size: 模型输入尺寸（宽高相同，默认 640）
 * - image_topic: 订阅的图像话题名
 * - mask_topic: 发布的掩码话题名
 * - enable_timing: 是否打印每帧耗时
 * - show_preview: 是否显示预览窗口
 * - obj_thresh: 目标置信度阈值（传入模型）
 * - mask_thresh: 掩码二值化阈值（传入模型）
 */

#include "rknn_cpp/rknn_seg_model.hpp"

#include <cv_bridge/cv_bridge.h>
#include <sensor_msgs/msg/image.hpp>

#include <memory>
#include <string>

#include "rclcpp/rclcpp.hpp"

/**
 * @class RknnSegNode
 * @brief ROS2 节点，封装 RKNN 分割推理
 *
 * 该节点将 RKNN 模型推理集成到 ROS2 生态中：
 * - 通过 cv_bridge 实现 ROS Image ↔ OpenCV Mat 转换
 * - 使用参数服务器管理可配置项
 * - 支持 launch 文件动态传参
 */
class RknnSegNode : public rclcpp::Node
{
public:
  /**
   * @brief 构造函数：声明参数、初始化模型、创建订阅/发布
   */
  RknnSegNode() : Node("rknn_seg_node")
  {
    // ========================
    // 参数声明
    // ========================
    this->declare_parameter<std::string>(
      "model_path",
      "/home/radxa/car_ws/model/best_rknn_model/best-rk3588.rknn");
    this->declare_parameter<int>("img_size", 640);
    this->declare_parameter<std::string>("image_topic", "/camera/image");
    this->declare_parameter<std::string>("mask_topic", "/car_vision/road_mask");
    this->declare_parameter<bool>("enable_timing", true);
    this->declare_parameter<bool>("show_preview", true);
    this->declare_parameter<double>("obj_thresh", 0.75);
    this->declare_parameter<double>("mask_thresh", 0.5);

    // 获取参数值
    const std::string model_path = this->get_parameter("model_path").as_string();
    const int img_size = this->get_parameter("img_size").as_int();
    const std::string image_topic = this->get_parameter("image_topic").as_string();
    const std::string mask_topic = this->get_parameter("mask_topic").as_string();
    enable_timing_ = this->get_parameter("enable_timing").as_bool();
    show_preview_ = this->get_parameter("show_preview").as_bool();
    const double obj_thresh = this->get_parameter("obj_thresh").as_double();
    const double mask_thresh = this->get_parameter("mask_thresh").as_double();

    // 打印参数值（调试用）
    RCLCPP_INFO(this->get_logger(), "model_path: %s", model_path.c_str());
    RCLCPP_INFO(this->get_logger(), "img_size: %d", img_size);
    RCLCPP_INFO(this->get_logger(), "image_topic: %s", image_topic.c_str());
    RCLCPP_INFO(this->get_logger(), "mask_topic: %s", mask_topic.c_str());
    RCLCPP_INFO(this->get_logger(), "enable_timing: %s", enable_timing_ ? "true" : "false");
    RCLCPP_INFO(this->get_logger(), "show_preview: %s", show_preview_ ? "true" : "false");
    RCLCPP_INFO(this->get_logger(), "obj_thresh: %.4f", obj_thresh);
    RCLCPP_INFO(this->get_logger(), "mask_thresh: %.4f", mask_thresh);

    // ========================
    // 构造模型配置
    // ========================
    rknn_cpp::ModelConfig config;
    config.img_size = img_size;
    config.obj_thresh = static_cast<float>(obj_thresh);
    config.mask_thresh = static_cast<float>(mask_thresh);

    // ========================
    // 模型初始化
    // ========================
    // 注意：模型初始化较慢，建议在节点启动时完成
    // 如果需要动态加载，可以改为懒加载模式
    model_ = std::make_unique<rknn_cpp::RknnSegModel>(model_path, config);
    model_->init();

    // ========================
    // 预览窗口初始化
    // ========================
    if (show_preview_) {
      cv::namedWindow("seg_mask_preview", cv::WINDOW_NORMAL);
    }

    // ========================
    // ROS2 通信初始化
    // ========================
    mask_publisher_ = this->create_publisher<sensor_msgs::msg::Image>(mask_topic, 10);

    // 订阅图像话题，队列深度设为 1 以获取最新帧，避免积压
    image_subscription_ = this->create_subscription<sensor_msgs::msg::Image>(
      image_topic, 1,
      std::bind(&RknnSegNode::imageCallback, this, std::placeholders::_1));

    RCLCPP_INFO(this->get_logger(), "RknnSegNode started, waiting for images on %s", image_topic.c_str());
  }

private:
  /**
   * @brief 图像回调函数：接收原始图像，执行推理，发布掩码
   *
   * 处理流程：
   * 1. cv_bridge 将 ROS Image 转换为 OpenCV Mat（BGR8）
   * 2. 调用模型推理获取二值掩码
   * 3. cv_bridge 将掩码转换为 ROS Image（MONO8）
   * 4. 发布到掩码话题
   * 5. 可选：显示预览窗口
   *
   * @param msg 原始图像消息
   */
  void imageCallback(const sensor_msgs::msg::Image::SharedPtr msg)
  {
    // Step 1: ROS Image → OpenCV Mat（BGR8）
    cv_bridge::CvImagePtr cv_ptr;
    try {
      cv_ptr = cv_bridge::toCvCopy(msg, sensor_msgs::image_encodings::BGR8);
    } catch (const cv_bridge::Exception & e) {
      RCLCPP_ERROR(this->get_logger(), "cv_bridge exception: %s", e.what());
      return;
    }

    // Step 2: 执行推理，获取二值掩码（0/255，CV_8UC1）
    // 掩码已经是黑底白色区域，无需额外处理
    cv::Mat mask = model_->segInfer(cv_ptr->image, enable_timing_);

    // Step 3: OpenCV Mat → ROS Image（MONO8）
    cv_bridge::CvImage mask_bridge;
    mask_bridge.header = msg->header;  // 保留时间戳和 frame_id
    mask_bridge.encoding = sensor_msgs::image_encodings::MONO8;
    mask_bridge.image = mask;

    // Step 4: 发布掩码
    mask_publisher_->publish(*mask_bridge.toImageMsg());

    // Step 5: 可选预览窗口
    if (show_preview_) {
      cv::imshow("seg_mask_preview", mask);
      cv::waitKey(1);  // 必须调用，否则窗口无响应
    }
  }

  // 成员变量
  std::unique_ptr<rknn_cpp::RknnSegModel> model_;       ///< RKNN 模型实例
  rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr mask_publisher_;      ///< 掩码发布者
  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr image_subscription_; ///< 图像订阅者
  bool enable_timing_ = true;   ///< 是否打印耗时
  bool show_preview_ = true;    ///< 是否显示预览
};

/**
 * @brief 节点入口
 */
int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  auto node = std::make_shared<RknnSegNode>();
  rclcpp::spin(node);
  rclcpp::shutdown();
  return 0;
}