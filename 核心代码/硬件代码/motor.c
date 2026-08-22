#include "motor.h"
#include "tim.h"
#include "gpio.h"
#include <math.h>

/****************************************
 电机1驱动（TIM3_CH3/PB0, TIM3_CH4/PB1）
 全部使用慢衰减模式：一个脚固定高，另一个脚输出PWM
 正转：IN1=1(999), IN2=PWM
 反转：IN1=PWM, IN2=1(999)
 停止：IN1=0, IN2=0
****************************************/
void Motor_Init(void)
{
    // 同时启动两个PWM通道
    HAL_TIM_PWM_Start(&htim3, TIM_CHANNEL_3);
    HAL_TIM_PWM_Start(&htim3, TIM_CHANNEL_4);

    // 初始状态：电机停止
    Motor_Stop();
}

void Motor_Forward(uint16_t speed)
{
    // 正转慢衰减：IN1=高(999), IN2=PWM
    __HAL_TIM_SET_COMPARE(&htim3, TIM_CHANNEL_3, 999); // PB0=高

    // PWM限幅
    if(speed < 200) speed = 200;
    if(speed > 999) speed = 999;
    __HAL_TIM_SET_COMPARE(&htim3, TIM_CHANNEL_4, speed); // PB1=PWM
}

void Motor_Backward(uint16_t speed)
{
    // 反转慢衰减：IN1=PWM, IN2=高(999)
    __HAL_TIM_SET_COMPARE(&htim3, TIM_CHANNEL_4, 999); // PB1=高

    // PWM限幅
    if(speed < 200) speed = 200;
    if(speed > 999) speed = 999;
    __HAL_TIM_SET_COMPARE(&htim3, TIM_CHANNEL_3, speed); // PB0=PWM
}

void Motor_Stop(void)
{
    // 两个脚都拉低 → 刹车停止
    __HAL_TIM_SET_COMPARE(&htim3, TIM_CHANNEL_3, 0);
    __HAL_TIM_SET_COMPARE(&htim3, TIM_CHANNEL_4, 0);
}

/****************************************
 电机2驱动（TIM2_CH1/PA0, TIM2_CH2/PA1）
 和电机1完全对称，统一慢衰减模式
****************************************/
void Motor2_Init(void)
{
    // 同时启动两个PWM通道
    HAL_TIM_PWM_Start(&htim2, TIM_CHANNEL_1);
    HAL_TIM_PWM_Start(&htim2, TIM_CHANNEL_2);

    // 初始状态：电机停止
    Motor2_Stop();
}

void Motor2_Forward(uint16_t speed)
{
    // 正转慢衰减：IN1=高(999), IN2=PWM
    __HAL_TIM_SET_COMPARE(&htim2, TIM_CHANNEL_1, 999); // PA0=高

    // PWM限幅
    if(speed < 200) speed = 200;
    if(speed > 999) speed = 999;
    __HAL_TIM_SET_COMPARE(&htim2, TIM_CHANNEL_2, speed); // PA1=PWM
}

void Motor2_Backward(uint16_t speed)
{
    // 反转慢衰减：IN1=PWM, IN2=高(999)
    __HAL_TIM_SET_COMPARE(&htim2, TIM_CHANNEL_2, 999); // PA1=高

    // PWM限幅
    if(speed < 200) speed = 200;
    if(speed > 999) speed = 999;
    __HAL_TIM_SET_COMPARE(&htim2, TIM_CHANNEL_1, speed); // PA0=PWM
}

void Motor2_Stop(void)
{
    // 两个脚都拉低 → 刹车停止
    __HAL_TIM_SET_COMPARE(&htim2, TIM_CHANNEL_1, 0);
    __HAL_TIM_SET_COMPARE(&htim2, TIM_CHANNEL_2, 0);
}

// ==========================================
// PWM ↔ 转速转换函数（保持不变）
// ==========================================
float PWM_To_Speed(uint16_t pwm)
{
    if(pwm < 200) return 0.0f;
    return -0.000321f * pwm * pwm + 0.987f * pwm - 128.5f;
}

uint16_t Speed_To_PWM(float target_speed)
{
    if(target_speed > 598.0f) target_speed = 598.0f;
    if(target_speed < 36.0f) return 0;

    float a = 0.000321f;
    float b = 0.987f;
    float c = target_speed + 128.5f;

    float delta = b*b - 4*a*c;
    if(delta < 0) return 0;

    float pwm_f = (b - sqrtf(delta)) / (2*a);
    uint16_t pwm = (uint16_t)pwm_f;

    if(pwm < 200) pwm = 200;
    if(pwm > 999) pwm = 999;

    return pwm;
}
