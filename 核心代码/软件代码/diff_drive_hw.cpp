// Copyright (c) 2022-2026, b»robotized group (template)
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include <limits>
#include <stdexcept>
#include <vector>

#include "diffbot_hw/diff_drive_hw.hpp"
#include "hardware_interface/types/hardware_interface_type_values.hpp"
#include "rclcpp/rclcpp.hpp"

namespace diffbot_hw
{

hardware_interface::CallbackReturn DiffDriveHWInterface::on_init(
  const hardware_interface::HardwareInfo & info)
{
  if (hardware_interface::SystemInterface::on_init(info) != CallbackReturn::SUCCESS)
  {
    return CallbackReturn::ERROR;
  }

  // 从 hardware info 中读取串口设备路径
  if (info_.hardware_parameters.find("device") == info_.hardware_parameters.end())
  {
    RCLCPP_ERROR(rclcpp::get_logger("DiffDriveHWInterface"), "Hardware parameter 'device' not found");
    return CallbackReturn::ERROR;
  }
  device_ = info_.hardware_parameters.at("device");

  // 从 hardware info 中读取串口参数（可选，有默认值）
  uint32_t baud_rate = 115200;
  if (info_.hardware_parameters.find("baud_rate") != info_.hardware_parameters.end())
  {
    try
    {
      baud_rate = static_cast<uint32_t>(std::stoul(info_.hardware_parameters.at("baud_rate")));
    }
    catch (const std::exception & e)
    {
      RCLCPP_WARN(
        rclcpp::get_logger("DiffDriveHWInterface"),
        "Invalid baud_rate '%s', using 115200: %s",
        info_.hardware_parameters.at("baud_rate").c_str(), e.what());
      baud_rate = 115200;
    }
  }

  // 可选缩放参数：用于把 ROS 侧 wheel command/state 映射到协议单位
  // - cmd_scale:  ROS command(rad/s) * cmd_scale -> 协议命令单位
  // - fbk_scale:  协议反馈单位 * fbk_scale -> ROS state(rad/s)
  if (info_.hardware_parameters.find("cmd_scale") != info_.hardware_parameters.end())
  {
    try {
      cmd_scale_ = std::stod(info_.hardware_parameters.at("cmd_scale"));
    } catch (const std::exception & e) {
      RCLCPP_WARN(
        rclcpp::get_logger("DiffDriveHWInterface"),
        "Invalid cmd_scale '%s', using 1.0: %s",
        info_.hardware_parameters.at("cmd_scale").c_str(), e.what());
      cmd_scale_ = 1.0;
    }
  }

  if (info_.hardware_parameters.find("fbk_scale") != info_.hardware_parameters.end())
  {
    try {
      fbk_scale_ = std::stod(info_.hardware_parameters.at("fbk_scale"));
    } catch (const std::exception & e) {
      RCLCPP_WARN(
        rclcpp::get_logger("DiffDriveHWInterface"),
        "Invalid fbk_scale '%s', using 1.0: %s",
        info_.hardware_parameters.at("fbk_scale").c_str(), e.what());
      fbk_scale_ = 1.0;
    }
  }

  // 打印硬件接口参数作为校验
  RCLCPP_INFO(
    rclcpp::get_logger("DiffDriveHWInterface"),
    "Hardware params: device=%s, baud_rate=%u, cmd_scale=%.4f, fbk_scale=%.4f",
    device_.c_str(), baud_rate, cmd_scale_, fbk_scale_);

  // 初始化串口（无硬件时软失败，继续运行）
  if (!serial_data_.init(device_, baud_rate))
  {
    RCLCPP_WARN(rclcpp::get_logger("DiffDriveHWInterface"),
                 "Failed to open serial port %s, running without hardware", device_.c_str());
  }

  hw_states_vel_.resize(info_.joints.size(), std::numeric_limits<double>::quiet_NaN());
  hw_states_pos_.resize(info_.joints.size(), std::numeric_limits<double>::quiet_NaN());
  hw_commands_.resize(info_.joints.size(), std::numeric_limits<double>::quiet_NaN());

  return CallbackReturn::SUCCESS;
}

hardware_interface::CallbackReturn DiffDriveHWInterface::on_configure(
  const rclcpp_lifecycle::State & /*previous_state*/)
{
  return CallbackReturn::SUCCESS;
}

std::vector<hardware_interface::StateInterface> DiffDriveHWInterface::export_state_interfaces()
{
  std::vector<hardware_interface::StateInterface> state_interfaces;
  for (size_t i = 0; i < info_.joints.size(); ++i)
  {
    state_interfaces.emplace_back(
      hardware_interface::StateInterface(
        info_.joints[i].name, hardware_interface::HW_IF_VELOCITY, &hw_states_vel_[i]));

    state_interfaces.emplace_back(
      hardware_interface::StateInterface(
        info_.joints[i].name, hardware_interface::HW_IF_POSITION, &hw_states_pos_[i]));
  }

  return state_interfaces;
}

std::vector<hardware_interface::CommandInterface> DiffDriveHWInterface::export_command_interfaces()
{
  std::vector<hardware_interface::CommandInterface> command_interfaces;
  for (size_t i = 0; i < info_.joints.size(); ++i)
  {
    command_interfaces.emplace_back(
      hardware_interface::CommandInterface(
        info_.joints[i].name, hardware_interface::HW_IF_VELOCITY, &hw_commands_[i]));
  }

  return command_interfaces;
}

hardware_interface::CallbackReturn DiffDriveHWInterface::on_activate(
  const rclcpp_lifecycle::State & /*previous_state*/)
{
  for (size_t i = 0; i < info_.joints.size(); ++i)
  {
    hw_commands_[i] = 0;
    hw_states_vel_[i] = 0;
    hw_states_pos_[i] = 0;
  }

  return CallbackReturn::SUCCESS;
}

hardware_interface::CallbackReturn DiffDriveHWInterface::on_deactivate(
  const rclcpp_lifecycle::State & /*previous_state*/)
{
  serial_data_.close();
  return CallbackReturn::SUCCESS;
}

hardware_interface::return_type DiffDriveHWInterface::read(
  const rclcpp::Time & /*time*/, const rclcpp::Duration & period)
{
  double left_actual = 0.0, right_actual = 0.0;
  serial_data_.receive_speed(left_actual, right_actual);

  hw_states_vel_[0] = left_actual * fbk_scale_;
  hw_states_vel_[1] = right_actual * fbk_scale_;

  // 通过角速度积分计算角位移
  hw_states_pos_[0] += period.seconds() * hw_states_vel_[0];
  hw_states_pos_[1] += period.seconds() * hw_states_vel_[1];

  return hardware_interface::return_type::OK;
}

hardware_interface::return_type DiffDriveHWInterface::write(
  const rclcpp::Time & /*time*/, const rclcpp::Duration & /*period*/)
{
  const double left_cmd = hw_commands_[0] * cmd_scale_;
  const double right_cmd = hw_commands_[1] * cmd_scale_;
  
  // TODO：后面把这里删除
  // WARN: 删掉
  // 打印接收到的 cmd_vel（经 diff_drive_controller 转换后的左右轮命令）
  // RCLCPP_INFO(
  //   rclcpp::get_logger("DiffDriveHWInterface"),
  //   "write: left_cmd=%.3f, right_cmd=%.3f (hw_commands: %.3f, %.3f, scale=%.3f)",
  //   left_cmd, right_cmd, hw_commands_[0], hw_commands_[1], cmd_scale_);

  serial_data_.send_cmd_speed(left_cmd, right_cmd);
  return hardware_interface::return_type::OK;
}

}  // namespace diffbot_hw

#include "pluginlib/class_list_macros.hpp"

PLUGINLIB_EXPORT_CLASS(
  diffbot_hw::DiffDriveHWInterface, hardware_interface::SystemInterface)
