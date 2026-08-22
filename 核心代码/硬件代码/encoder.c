#include "encoder.h"
#include <string.h>
/* ========================================== */
/* ========== 全局变量定义 =================== */
/* ========================================== */

SingleEncoder_t g_encoder1 = {0}; /* 电机1 (TIM8) */
SingleEncoder_t g_encoder2 = {0}; /* 电机2 (TIM4) */

/* ========================================== */
/* ========== 封装的启动函数 ================= */
/* ========================================== */

void Encoder_Init(void)
{
    /* 1. 启动 TIM8 (编码器1) */
    HAL_TIM_Encoder_Start(&htim8, TIM_CHANNEL_ALL);
    __HAL_TIM_ENABLE_IT(&htim8, TIM_IT_UPDATE);
    __HAL_TIM_CLEAR_FLAG(&htim8, TIM_IT_UPDATE);

    /* 2. 启动 TIM4 (编码器2) */
    HAL_TIM_Encoder_Start(&htim4, TIM_CHANNEL_ALL);
    __HAL_TIM_ENABLE_IT(&htim4, TIM_IT_UPDATE);
    __HAL_TIM_CLEAR_FLAG(&htim4, TIM_IT_UPDATE);

    /* 3. 启动 TIM6 (测速定时器) */
    HAL_TIM_Base_Start_IT(&htim6);
    __HAL_TIM_CLEAR_IT(&htim6, TIM_IT_UPDATE);
}

/* ========================================== */
/* ========== 通用获取编码器值函数 =========== */
/* ========================================== */

int Encoder_GetTotalCount(TIM_HandleTypeDef *htim)
{
    volatile int *p_overflow;
    int current_cnt = __HAL_TIM_GET_COUNTER(htim);

    /* 判断是 TIM8 还是 TIM4 */
    if (htim->Instance == TIM8)
    {
        p_overflow = &g_encoder1.overflow_count;
    }
    else if (htim->Instance == TIM4)
    {
        p_overflow = &g_encoder2.overflow_count;
    }
    else
    {
        return 0;
    }

    return (int32_t)current_cnt + (*p_overflow) * 65536;
}

/* ========================================== */
/* ========== 速度计算函数 =================== */
/* ========================================== */

void speed_computer(int32_t enc1_now, int32_t enc2_now, uint8_t ms)
{
    uint8_t i = 0, j = 0;
    float temp = 0.0;
    static uint8_t sp_count = 0;
    // 两路独立滤波数组
    static float speed_arr1[10] = {0.0};
    static float speed_arr2[10] = {0.0};
    static uint8_t k1 = 0, k2 = 0;

    if (sp_count == ms)  // 50ms 执行一次（和你原来完全一样！）
    {
        // -------- 第一路 TIM8 速度计算 --------
        g_encoder1.encode_now = enc1_now;
        int delta1 = g_encoder1.encode_now - g_encoder1.encode_old;
        g_encoder1.speed = (float)(delta1 * ((1000 / ms) * 60.0) / REDUCTION_RATIO / ROTO_RATIO );
        g_encoder1.encode_old = g_encoder1.encode_now;

        speed_arr1[k1++] = g_encoder1.speed;
        if(k1 >= 10) k1 = 0;

        // -------- 第二路 TIM4 速度计算 --------
        g_encoder2.encode_now = enc2_now;
        int delta2 = g_encoder2.encode_now - g_encoder2.encode_old;
        g_encoder2.speed = (float)(delta2 * ((1000 / ms) * 60.0) / REDUCTION_RATIO / ROTO_RATIO );
        g_encoder2.encode_old = g_encoder2.encode_now;

        speed_arr2[k2++] = g_encoder2.speed;
        if(k2 >= 10) k2 = 0;

        sp_count = 0;
    }
    sp_count ++;
}

/* ========================================== */
/* ========== 中断回调函数 =================== */
/* ========================================== */

void HAL_TIM_PeriodElapsedCallback(TIM_HandleTypeDef *htim)
{
    /* 1. TIM8 溢出处理 (第一路) */
    if (htim->Instance == TIM8)
    {
        if(__HAL_TIM_IS_TIM_COUNTING_DOWN(&htim8))
            g_encoder1.overflow_count--;
        else
            g_encoder1.overflow_count++;
    }
    /* 2. TIM4 溢出处理 (第二路) */
    else if (htim->Instance == TIM4)
    {
        if(__HAL_TIM_IS_TIM_COUNTING_DOWN(&htim4))
            g_encoder2.overflow_count--;
        else
            g_encoder2.overflow_count++;
    }
    /* 3. TIM6 测速处理 */
    else if (htim->Instance == TIM6)
    {
        /* 读取 TIM8 和 TIM4 */
        int enc1 = Encoder_GetTotalCount(&htim8);
        int enc2 = Encoder_GetTotalCount(&htim4);

        speed_computer(enc1, enc2, 50);
    }
}
