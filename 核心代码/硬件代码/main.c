/* USER CODE BEGIN Header */
/**
  ******************************************************************************
  * @file           : main.c
  * @brief          : 左右轮独立PID调速+串口上位机控制版
  ******************************************************************************
  */
/* USER CODE END Header */
/* Includes ------------------------------------------------------------------*/
#include "main.h"
#include "tim.h"
#include "usart.h"
#include "gpio.h"

/* Private includes ----------------------------------------------------------*/
/* USER CODE BEGIN Includes */
#include "encoder.h"
#include "motor.h"
#include "pid.h"
#include "rc522.h"
#include "syn6288.h"
#include <stdio.h>
#include <string.h>
#include <stdlib.h> // 用于atof函数
#include <math.h>
/* USER CODE END Includes */

/* Private typedef -----------------------------------------------------------*/
/* USER CODE BEGIN PTD */

/* USER CODE END PTD */

/* Private define ------------------------------------------------------------*/
/* USER CODE BEGIN PD */
// PID调试宏定义
#define PID_LOOP_TIME 50    // PID计算周期(ms)，和编码器测速周期一致
#define SPEED_SWITCH_TIME 3000 // 速度切换间隔(ms) = 3秒
#define MAX_PWM 999          // 最大PWM
#define MIN_PWM 40           // 最小PWM(死区)
#define MAX_SPEED 50.0f      // 最大允许目标速度(防止输入过大)
#define UART_RX_BUF_SIZE 32  // 串口接收缓冲区大小
/* USER CODE END PD */

/* Private macro -------------------------------------------------------------*/
/* USER CODE BEGIN PM */

/* USER CODE END PM */

/* Private variables ---------------------------------------------------------*/

/* USER CODE BEGIN PV */
// 舵机相关
uint8_t servo_cur_angle = 90;  // 当前舵机角度，上电默认90°中位
#define SERVO_STEP 10           // 每次左转/右转的步进角度（可改5/15/20）
// RC522读卡相关
uint8_t CT[2];       // 卡类型
uint8_t SN[4];       // 卡号
uint32_t last_card_time = 0; // 上次读卡时间戳，防重复触发
#define CARD_SCAN_INTERVAL 200 // 读卡扫描间隔(ms)，不用每次循环都读

uint32_t last_loop_time = 0;
uint32_t last_switch_time = 0; // 上一次切换速度的时间
uint8_t speed_level = 0;       // 当前速度档位

PID_t pid_left;   // 左轮 PID
PID_t pid_right;  // 右轮 PID

// VOFA发送分频：每 2 个PID周期发一次 = 50ms × 2 = 100ms
#define VOFA_SEND_INTERVAL  2
uint8_t vofa_send_cnt = 0;


// 自动调速档位表（可自行修改增减）
const float speed_table[] = {-25.0f, -25.0f, -25.0f, -25.0f, -25.0f};
const uint8_t speed_table_size = sizeof(speed_table)/sizeof(speed_table[0]);

// 左右轮独立目标速度
float target_speed_left = -15.0f;
float target_speed_right = 15.0f;

uint8_t debug_mode = 2;       // 默认双轮同步调试
uint8_t auto_speed_enable = 0;// 自动阶梯调速开关(1=开启,0=关闭)

// 串口接收相关变量
uint8_t uart_rx_data;         // 单个字节接收缓冲区
uint8_t uart_rx_buf[UART_RX_BUF_SIZE]; // 接收帧缓冲区
uint8_t uart_rx_index = 0;    // 接收索引
uint8_t uart_rx_complete = 0; // 一帧数据接收完成标志
/* USER CODE END PV */

/* Private function prototypes -----------------------------------------------*/
void SystemClock_Config(void);
/* USER CODE BEGIN PFP */

/* USER CODE END PFP */

/* Private user code ---------------------------------------------------------*/
/* USER CODE BEGIN 0 */
/**
 * @brief  180°舵机设置绝对角度
 * @param  angle: 0~180 度
 */
void Servo_SetAngle(uint8_t angle)
{
    // 硬件限幅，防止超行程
    if(angle > 180) angle = 180;

    // 角度转CCR：0°=500(0.5ms)  90°=1500(1.5ms)  180°=2500(2.5ms)
    uint16_t ccr = 500 + (uint16_t)(angle * 2000.0f / 180.0f);
    __HAL_TIM_SET_COMPARE(&htim1, TIM_CHANNEL_1, ccr);

    // 同步更新当前角度
    servo_cur_angle = angle;
}
#include <stdint.h>
extern UART_HandleTypeDef huart4;

// 只发两个轮速：left, right
void vofa_send_two_speed(int left, int right)
{
    char buf[32];
    sprintf(buf, "%d,%d\n", left, right);
    HAL_UART_Transmit(&huart4, (uint8_t*)buf, strlen(buf), 100);
}

// PID输出限幅函数
float pid_limit(float output, float min, float max)
{
    if(output > max) return max;
    if(output < min) return min;
    return output;
}

// 升级后的VOFA PID调试发送函数（6条曲线）
// 格式：左目标,右目标,左实际,右实际,左PWM,右PWM

void vofa_send_pid_data(int target_left, int target_right, int left, int right, int pwm_left, int pwm_right)
{
    char buf[64];
    sprintf(buf, "%d,%d,%d,%d,%d,%d\n", target_left, target_right, left, right, pwm_left, pwm_right);
    HAL_UART_Transmit(&huart4, (uint8_t*)buf, strlen(buf), 100);
}

void uart_parse_command(uint8_t *buf, uint16_t len)
{
    if(len < 1) return;

    // ====================== 最高优先级：紧急停止 ======================
    if(buf[0] == '0' || buf[0] == 'X' || buf[0] == 'x')
    {
        Motor_Stop();
        Motor2_Stop();
        target_speed_left = 0.0f;
        target_speed_right = 0.0f;
        PID_Init(&pid_left,  pid_left.Kp, pid_left.Ki, pid_left.Kd);
        PID_Init(&pid_right, pid_right.Kp, pid_right.Ki, pid_right.Kd);
        return;
    }

    // ====================== 核心指令：LxxRxx 双轮独立调速（支持正负） ======================
    char *l_pos = strchr((char*)buf, 'L');
    if(l_pos == NULL) l_pos = strchr((char*)buf, 'l');
    char *r_pos = strchr((char*)buf, 'R');
    if(r_pos == NULL) r_pos = strchr((char*)buf, 'r');

    if(l_pos != NULL && r_pos != NULL)
    {
        float left_speed, right_speed;
        if(l_pos < r_pos)
        {
            left_speed = atof(l_pos + 1);
            right_speed = atof(r_pos + 1);
        }
        else
        {
            right_speed = atof(r_pos + 1);
            left_speed = atof(l_pos + 1);
        }
        // 全范围限幅，正负都支持
        target_speed_left = pid_limit(left_speed, -MAX_SPEED, MAX_SPEED);
        target_speed_right = pid_limit(right_speed, -MAX_SPEED, MAX_SPEED);
        return;
    }

    // ====================== 单字符指令集：电机单轮调速 + 舵机控制 + 调试模式 ======================
    switch(buf[0])
    {
        // 只调左轮
        case 'L':
        case 'l':
            target_speed_left = atof((char*)&buf[1]);
            target_speed_left = pid_limit(target_speed_left, -MAX_SPEED, MAX_SPEED);
            break;

        // 只调右轮
        case 'R':
        case 'r':
            target_speed_right = atof((char*)&buf[1]);
            target_speed_right = pid_limit(target_speed_right, -MAX_SPEED, MAX_SPEED);
            break;

        // ========== 新增：舵机控制指令 ==========
        case 'S':
        case 's':
        {
            // 步进左转：SL / sl，每次减SERVO_STEP度
            if(buf[1] == 'L' || buf[1] == 'l')
            {
                if(servo_cur_angle >= SERVO_STEP)
                    servo_cur_angle -= SERVO_STEP;
                else
                    servo_cur_angle = 0; // 到0度限位
                Servo_SetAngle(servo_cur_angle);
            }
            // 步进右转：SR / sr，每次加SERVO_STEP度
            else if(buf[1] == 'R' || buf[1] == 'r')
            {
                if(servo_cur_angle <= 180 - SERVO_STEP)
                    servo_cur_angle += SERVO_STEP;
                else
                    servo_cur_angle = 180; // 到180度限位
                Servo_SetAngle(servo_cur_angle);
            }
            // 直接转到指定角度：S0 / S90 / S180
            else
            {
                float angle = atof((char*)&buf[1]);
                if(angle < 0) angle = 0;
                if(angle > 180) angle = 180;
                Servo_SetAngle((uint8_t)angle);
            }
            break;
        }

        // 切换调试模式
        case 'D':
        case 'd':
            if(buf[1] >= '0' && buf[1] <= '2')
            {
                debug_mode = buf[1] - '0';
                Motor_Stop();
                Motor2_Stop();
                PID_Init(&pid_left,  pid_left.Kp, pid_left.Ki, pid_left.Kd);
                PID_Init(&pid_right, pid_right.Kp, pid_right.Ki, pid_right.Kd);
            }
            break;

        default:
            break;
    }
}
// 串口接收完成回调函数（HAL库中断回调）
void HAL_UART_RxCpltCallback(UART_HandleTypeDef *huart)
{
    if(huart->Instance == UART4)
    {
        // 接收到换行符或回车符，认为一帧数据接收完成
        if(uart_rx_data == '\n' || uart_rx_data == '\r')
        {
            uart_rx_buf[uart_rx_index] = '\0'; // 字符串结束符
            uart_rx_complete = 1;
            uart_rx_index = 0;
        }
        else
        {
            // 缓冲区未满时继续接收
            if(uart_rx_index < UART_RX_BUF_SIZE - 1)
            {
                uart_rx_buf[uart_rx_index++] = uart_rx_data;
            }
            else
            {
                // 缓冲区溢出，重置
                uart_rx_index = 0;
            }
        }

        // 开启下一次接收
        HAL_UART_Receive_IT(&huart4, &uart_rx_data, 1);
    }
}
/* USER CODE END 0 */

/**
  * @brief  The application entry point.
  * @retval int
  */
int main(void)
{

  /* USER CODE BEGIN 1 */

  /* USER CODE END 1 */

  /* MCU Configuration--------------------------------------------------------*/

  /* Reset of all peripherals, Initializes the Flash interface and the Systick. */
  HAL_Init();

  /* USER CODE BEGIN Init */

  /* USER CODE END Init */

  /* Configure the system clock */
  SystemClock_Config();

  /* USER CODE BEGIN SysInit */

  /* USER CODE END SysInit */

  /* Initialize all configured peripherals */
  MX_GPIO_Init();
  MX_TIM6_Init();
  MX_TIM8_Init();
  MX_TIM4_Init();
  MX_UART4_Init();
  MX_TIM2_Init();
  MX_TIM3_Init();
  MX_USART3_UART_Init();
  MX_TIM1_Init();
  /* USER CODE BEGIN 2 */
  Encoder_Init();
  Motor_Init();   // 初始化电机1
  Motor2_Init();  // 初始化电机2
  // 启动舵机PWM
  HAL_TIM_PWM_Start(&htim1, TIM_CHANNEL_1);
  __HAL_TIM_MOE_ENABLE(&htim1);
  Servo_SetAngle(90); // 上电默认停在90°正中



  // 初始化PID（保持你原来的参数）
  PID_Init(&pid_left,  1.0f, 0.3f, 2.0f);
  PID_Init(&pid_right, 1.0f, 0.3f, 2.0f);

  Motor_Stop();
  Motor2_Stop();

  // ====== 新增：RC522初始化 ======
   RC522_GPIO_Init();
   PcdReset();
   PcdAntennaOn();

  // 开启UART4接收中断（必须加这一行！）
  HAL_UART_Receive_IT(&huart4, &uart_rx_data, 1);

  /* USER CODE END 2 */

  /* Infinite loop */
  /* USER CODE BEGIN WHILE */
  while (1)
  {
    /* USER CODE END WHILE */

    /* USER CODE BEGIN 3 */
    // 处理串口接收完成的指令
    if(uart_rx_complete)
    {
        uart_parse_command(uart_rx_buf, strlen((char*)uart_rx_buf));
        uart_rx_complete = 0; // 清除接收完成标志
    }
    // ====== 新增：非阻塞RC522读卡 ======
    if(HAL_GetTick() - last_card_time >= CARD_SCAN_INTERVAL)
       {
           last_card_time = HAL_GetTick();

           // 只做一次卡片检测，读到就处理，读不到立刻退出，绝不阻塞
           if(PcdRequest(PICC_REQALL, CT) == MI_OK)
           {
               if(PcdAnticoll(SN) == MI_OK)
               {
                   if(PcdSelect(SN) == MI_OK)
                   {
                       // 读卡成功：向上位机发送卡号（带前缀，避免和VOFA数据混淆）
                       char card_buf[32];
                       sprintf(card_buf, "CARD:%02X%02X%02X%02X\r\n", SN[0], SN[1], SN[2], SN[3]);
                       HAL_UART_Transmit(&huart4, (uint8_t*)card_buf, strlen(card_buf), 100);

                       // 这里以后可以加：刷卡触发电机动作（比如停车、自旋）
                   }
               }
           }
       }
    if (HAL_GetTick() - last_loop_time >= PID_LOOP_TIME)
    {
        last_loop_time = HAL_GetTick();

        // ==============================
        // 自动阶梯调速逻辑（可通过串口开关）
        // ==============================
        if(auto_speed_enable && (HAL_GetTick() - last_switch_time >= SPEED_SWITCH_TIME))
        {
            last_switch_time = HAL_GetTick();

            // 切换到下一个速度档位
            speed_level = (speed_level + 1) % speed_table_size;
            // 自动调速时同时设置左右轮速度
            target_speed_left = speed_table[speed_level];
            target_speed_right = speed_table[speed_level];

            // 切换速度时清空PID积分（可选，根据你的调试情况决定是否开启）
            //PID_Init(&pid_left,  0.2f, 0.55f, 0.55f);
            //PID_Init(&pid_right, 0.2f, 0.55f, 0.55f);
        }

        // 1. 读取编码器实际转速（保持你原来的正负号处理）
        int actual_left  = (int)- g_encoder2.speed;
        int actual_right = (int)  g_encoder1.speed;


        // 2. 计算PID输出（带符号，代表调节方向）
        float pid_out_left  = PID_Calc(&pid_left,  fabsf(target_speed_left),  fabsf(actual_left));
        float pid_out_right = PID_Calc(&pid_right, fabsf(target_speed_right), fabsf(actual_right));

        // 3. 按方向分别换算PWM（前进反极性，倒车正极性，完全隔离）
        float pwm_left, pwm_right;

        // 左轮PWM换算
        if(target_speed_left > 0)
        {
            // 前进：反极性，和你原来的逻辑完全一致
            pwm_left = 1000 - pid_out_left;
        }
        else if(target_speed_left < 0)
        {
            // 倒车：正极性，PID输出直接当PWM
            pwm_left = 1000 - pid_out_left;
        }
        else
        {
            pwm_left = 0;
        }

        // 右轮PWM换算
        if(target_speed_right > 0)
        {
            pwm_right = 1000 - pid_out_right;
        }
        else if(target_speed_right < 0)
        {
            pwm_right = 1000 - pid_out_right;
        }
        else
        {
            pwm_right = 0;
        }

        // 3.统一限幅（前进倒车共用，MIN_PWM/MAX_PWM都生效）
        pwm_left  = pid_limit(pwm_left,  MIN_PWM, MAX_PWM);
        pwm_right = pid_limit(pwm_right, MIN_PWM, MAX_PWM);

        // 4. 根据调试模式驱动电机（保持原逻辑不变）
        switch(debug_mode)
        {
            case 0: // 单轮左轮调试
                Motor_Backward((uint16_t)pwm_left);
                Motor2_Stop();
                break;

            case 1: // 单轮右轮调试
                Motor_Stop();
                Motor2_Forward((uint16_t)pwm_right);
                break;

            case 2: // 双轮同步调试（前进/倒车/停车自动切换，左右轮独立）
                // ========== 左轮独立方向控制 ==========
                if(target_speed_left > 0)
                {
                    // 前进：和你原来的代码完全一样，不动
                    Motor_Backward((uint16_t)pwm_left);
                }
                else if(target_speed_left < 0)
                {
                    // 倒车：切换驱动函数，正极性PWM
                    Motor_Forward((uint16_t)pwm_left);
                }
                else
                {
                    Motor_Stop();
                }

                // ========== 右轮独立方向控制 ==========
                if(target_speed_right > 0)
                {
                    // 前进：和你原来的代码完全一样，不动
                    Motor2_Forward((uint16_t)pwm_right);
                }
                else if(target_speed_right < 0)
                {
                    // 倒车：切换驱动函数，正极性PWM
                    Motor2_Backward((uint16_t)pwm_right);
                }
                else
                {
                    Motor2_Stop();
                }
                break;

        }
        //vofa_send_two_speed(actual_left, actual_right);
        // 100ms发送一次波形（每2个PID周期发1次）
        vofa_send_cnt++;
        if(vofa_send_cnt >= VOFA_SEND_INTERVAL)
        {
            vofa_send_cnt = 0;
            vofa_send_pid_data((int)target_speed_left, (int)target_speed_right,
                                actual_left, actual_right,
                               (int)pwm_left, (int)pwm_right);
        }
    }
  /* USER CODE END 3 */
}
}
/**
  * @brief System Clock Configuration
  * @retval None
  */
void SystemClock_Config(void)
{
  RCC_OscInitTypeDef RCC_OscInitStruct = {0};
  RCC_ClkInitTypeDef RCC_ClkInitStruct = {0};

  /** Configure the main internal regulator output voltage
  */
  __HAL_RCC_PWR_CLK_ENABLE();
  __HAL_PWR_VOLTAGESCALING_CONFIG(PWR_REGULATOR_VOLTAGE_SCALE1);

  /** Initializes the RCC Oscillators according to the specified parameters
  * in the RCC_OscInitTypeDef structure.
  */
  RCC_OscInitStruct.OscillatorType = RCC_OSCILLATORTYPE_HSI;
  RCC_OscInitStruct.HSIState = RCC_HSI_ON;
  RCC_OscInitStruct.HSICalibrationValue = RCC_HSICALIBRATION_DEFAULT;
  RCC_OscInitStruct.PLL.PLLState = RCC_PLL_ON;
  RCC_OscInitStruct.PLL.PLLSource = RCC_PLLSOURCE_HSI;
  RCC_OscInitStruct.PLL.PLLM = 8;
  RCC_OscInitStruct.PLL.PLLN = 84;
  RCC_OscInitStruct.PLL.PLLP = RCC_PLLP_DIV2;
  RCC_OscInitStruct.PLL.PLLQ = 4;
  if (HAL_RCC_OscConfig(&RCC_OscInitStruct) != HAL_OK)
  {
    Error_Handler();
  }

  /** Initializes the CPU, AHB and APB buses clocks
  */
  RCC_ClkInitStruct.ClockType = RCC_CLOCKTYPE_HCLK|RCC_CLOCKTYPE_SYSCLK
                              |RCC_CLOCKTYPE_PCLK1|RCC_CLOCKTYPE_PCLK2;
  RCC_ClkInitStruct.SYSCLKSource = RCC_SYSCLKSOURCE_PLLCLK;
  RCC_ClkInitStruct.AHBCLKDivider = RCC_SYSCLK_DIV1;
  RCC_ClkInitStruct.APB1CLKDivider = RCC_HCLK_DIV2;
  RCC_ClkInitStruct.APB2CLKDivider = RCC_HCLK_DIV1;

  if (HAL_RCC_ClockConfig(&RCC_ClkInitStruct, FLASH_LATENCY_2) != HAL_OK)
  {
    Error_Handler();
  }
}

/* USER CODE BEGIN 4 */

/* USER CODE END 4 */

/**
  * @brief  This function is executed in case of error occurrence.
  * @retval None
  */
void Error_Handler(void)
{
  /* USER CODE BEGIN Error_Handler_Debug */
  __disable_irq();
  while (1)
  {
  }
  /* USER CODE END Error_Handler_Debug */
}
#ifdef USE_FULL_ASSERT
/**
  * @brief  Reports the name of the source file and the source line number
  *         where the assert_param error has occurred.
  * @param  file: pointer to the source file name
  * @param  line: assert_param error line source number
  * @retval None
  */
void assert_failed(uint8_t *file, uint32_t line)
{
  /* USER CODE BEGIN 6 */
  /* User can add his own implementation to report the file name and line number,
     ex: printf("Wrong parameters value: file %s on line %d\r\n", file, line) */
  /* USER CODE END 6 */
}
#endif /* USE_FULL_ASSERT */
