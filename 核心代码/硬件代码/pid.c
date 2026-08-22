#include "pid.h"

/****************************************
 函数：PID 初始化
 作用：清零所有变量，设置 PID 参数
****************************************/
void PID_Init(PID_t *pid, float kp, float ki, float kd)
{
    pid->Kp = kp;
    pid->Ki = ki;
    pid->Kd = kd;

    pid->target = 0.0f;
    pid->actual = 0.0f;
    pid->error = 0.0f;
    pid->last_error = 0.0f;
    pid->integral = 0.0f;
    pid->output = 0.0f;
}

/****************************************
 函数：PID 计算（核心）
 作用：输入目标值和实际值，返回 PID 输出
 特点：带积分限幅，防止饱和
****************************************/
float PID_Calc(PID_t *pid, float target, float actual)
{
    pid->target = target;
    pid->actual = actual;

    // 1. 计算误差
    pid->error = pid->target - pid->actual;

    // 2. 积分项（带限幅，防止积分饱和）
    pid->integral += pid->error;
    if (pid->integral > 1000.0f)  pid->integral = 1000.0f;
    if (pid->integral < -1000.0f) pid->integral = -1000.0f;

    // 3. 微分项（误差变化率）
    float derivative = pid->error - pid->last_error;

    // 4. PID 标准公式
    pid->output = pid->Kp * pid->error
                + pid->Ki * pid->integral
                + pid->Kd * derivative;

    // 5. 保存上一次误差
    pid->last_error = pid->error;

    return pid->output;
}
