// task: Perform 448-bit ECC point multiplication `k*P` (Montgomery ladder, Curve448)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ int8_t mul(int8_t a, int8_t b) {
    return __umulhi(a, b);
}

extern "C" __global__ void kernel_entry(const char *k, const char *P, char *Q) {
    int tid = threadIdx.x;
    int ptIdx = tid % 16;

    int8_t Q_x[56];
    int8_t Q_y[56];
    int8_t P_x[56] = {0};
    int8_t P_y[56] = {0};

    for (int i = 0; i < 56; ++i) {
        P_x[i] = P[i * 2];
        P_y[i] = P[i * 2 + 1];
    }

    Q_x[tid / 16] = (tid % 16 == 0);
    Q_y[tid / 16] = 0;

    for (int i = 0; i < 56; ++i) {
        int8_t k_bit = ((k[i >> 3] & (1 << (7 - (i & 7)))) != 0);
        if (k_bit) {
            Q_x[tid / 16] = P_x[ptIdx];
            Q_y[tid / 16] = P_y[ptIdx];
        } else {
            int8_t t_x[56], t_y[56];
            for (int j = 0; j < 56; ++j) {
                t_x[j] = mul(Q_x[tid / 16], Q_x[j]) + mul(mul(2, Q_y[tid / 16]), Q_y[j]);
                t_y[j] = mul(Q_y[tid / 16], Q_x[j]) - mul(2, mul(Q_x[tid / 16], Q_y[j]));
            }
            for (int j = 0; j < 56; ++j) {
                Q_x[tid / 16] += t_x[j];
                Q_y[tid / 16] += t_y[j];
            }
        }
    }

    // Removed __syncthreads() here
    /*for (int i = 0; i < 56; ++i) {
        int8_t Q_x_i = Q_x[i];
        int8_t Q_y_i = Q_y[i];
        Q[2 * i] = Q_x_i;
        Q[2 * i + 1] = Q_y_i;
    }*/

    for (int i = 0; i < 56; ++i) {
        int8_t Q_x_i = __ldca(&Q_x[i]);
        int8_t Q_y_i = __ldca(&Q_y[i]);
        Q[2 * i] = Q_x_i;
        Q[2 * i + 1] = Q_y_i;
    }
}
