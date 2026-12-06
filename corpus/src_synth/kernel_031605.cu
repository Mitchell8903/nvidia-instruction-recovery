// task: Kalman filter covariance prediction (P_k|k-1 = F * P_k-1|k-1 * F^T + Q, float)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* F, 
    const float* P_k_minus_1,
    const float* Q,
    float* P_k,
    int N)
{
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < N) {
        float p[9];
        for (int i = 0; i < 9; ++i) {
            p[i] = 0.0f;
        }

        for (int j = 0; j < 3; ++j) {
            for (int k = 0; k < 3; ++k) {
                float F_j_k = F[j * 3 + k];
                float P_k_minus_1_j_k = P_k_minus_1[idx * 9 + j * 3 + k];
                p[j * 3 + k] += F_j_k * P_k_minus_1_j_k;
            }
        }

        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                float F_i_j = F[i * 3 + j];
                p[j * 3 + i] += F_i_j;
            }
        }

        for (int i = 0; i < 9; ++i) {
            P_k[idx * 9 + i] = p[i] + Q[i];
        }
    }
}
