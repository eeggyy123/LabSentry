#ifndef __ENCODER_H
#define __ENCODER_H

#ifdef __cplusplus
extern "C" {
#endif

#include "stm32f4xx_hal.h"

/* ========================================== */
/* ========== 核心参数宏定义 ================= */
/* ========================================== */

#define ROTO_RATIO      52  /* 线数*倍频系数 */
#define REDUCTION_RATIO 90  /* 减速比 */

/* ========================================== */
/* ========== 单路编码器数据结构 ============= */
/* ========================================== */

typedef struct
{
  int encode_old;                  /* 上一次计数值 */
  int encode_now;                  /* 当前计数值 */
  float speed;                     /* 编码器速度 */
  volatile int overflow_count;     /* 溢出次数 */
} SingleEncoder_t;

/* ========================================== */
/* ========== 全局变量声明 =================== */
/* ========================================== */

extern SingleEncoder_t g_encoder1; /* 电机1 (TIM8) */
extern SingleEncoder_t g_encoder2; /* 电机2 (TIM4) */

/* 引用 CubeMX 生成的句柄 */
extern TIM_HandleTypeDef htim8;  /* 原来是 htim3，现在是 htim8 */
extern TIM_HandleTypeDef htim4;  /* 第二路 htim4 */
extern TIM_HandleTypeDef htim6;

/* ========================================== */
/* ========== 函数声明 ===================== */
/* ========================================== */

void Encoder_Init(void);
int  Encoder_GetTotalCount(TIM_HandleTypeDef *htim);
void speed_computer(int32_t enc1_now, int32_t enc2_now, uint8_t ms);

#ifdef __cplusplus
}
#endif

#endif /* __ENCODER_H */
