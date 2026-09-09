/*
 * firmware_demo/main.c
 *
 * 最小 STM32 风格寄存器级 LED 闪烁程序。
 *
 * 注意：本文件故意包含若干 MISRA-C 违规，用于演示
 * pico 的 review_firmware_code 工具（MISRA-C 审查）。
 * 不要把这些违规视为推荐写法。
 */

#include <stdint.h>

/* 模拟 STM32 GPIOA 寄存器映射（真实硬件会通过 Datasheet RAG 查询） */
#define GPIOA_BASE       (0x48000000u)
#define GPIOA_MODER      (*(volatile uint32_t *)(GPIOA_BASE + 0x00))
#define GPIOA_ODR         (*(volatile uint32_t *)(GPIOA_BASE + 0x14))
#define RCC_AHB1ENR      (*(volatile uint32_t *)(0x40023800u + 0x30))

#define LED_PIN          (5u)

static void delay(volatile uint32_t count)
{
    while (count--) {
        /* 空循环，靠 volatile 防止被优化掉 */
    }
}

static void led_init(void)
{
    RCC_AHB1ENR |= (1u << 0);            /* 使能 GPIOA 时钟 */
    GPIOA_MODER &= ~(3u << (LED_PIN * 2));
    GPIOA_MODER |= (1u << (LED_PIN * 2)); /* 输出模式 */
}

static void led_toggle(void)
{
    GPIOA_ODR ^= (1u << LED_PIN);
}

int main(void)
{
    int status;                          /* MISRA-C R9.1: 未初始化即使用 */
    led_init();
    status = status + 1;                 /* 未初始化变量参与运算 */

    while (1) {
        led_toggle();
        delay(200000u);
    }

    return status;                       /* 不可达，但 status 未初始化 */
}
