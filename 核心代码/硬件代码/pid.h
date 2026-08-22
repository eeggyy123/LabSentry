#ifndef __PID_H
#define __PID_H

#include "main.h"

// PID 核心结构体
typedef struct {
    float Kp;         // 比例系数
    float Ki;         // 积分系数
    float Kd;         // 微分系数

    float target;     // 目标值
    float actual;     // 实际值
    float error;      // 当前误差
    float last_error; // 上一次误差

    float integral;   // 积分累加项
    float output;     // 最终输出
} PID_t;

// 函数声明
void PID_Init(PID_t *pid, float kp, float ki, float kd);
float PID_Calc(PID_t *pid, float target, float actual);

#endif
