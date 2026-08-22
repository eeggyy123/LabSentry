#ifndef __MOTOR_H
#define __MOTOR_H

#include "main.h"  // 包含STM32基础定义

void Motor_Init(void);
void Motor_Forward(uint16_t speed);
void Motor_Backward(uint16_t speed);
void Motor_Stop(void);

// 【全新添加】电机2函数
void Motor2_Init(void);
void Motor2_Forward(uint16_t speed);
void Motor2_Backward(uint16_t speed);
void Motor2_Stop(void);

// 【新增】PWM和转速转换函数
float PWM_To_Speed(uint16_t pwm);       // 给定PWM，返回转速
uint16_t Speed_To_PWM(float target_speed); // 给定转速，返回PWM
#endif
