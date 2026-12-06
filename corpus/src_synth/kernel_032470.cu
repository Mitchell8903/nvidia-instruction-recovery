// task: Global alignment traceback (int, texture memory for scoring)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const int* a, const int* b, const float* scores, char* c, int na, int nb, int gap) {
    __shared__ int dp[32];
    
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i >= na || j >= nb) {
        return;
    }

    dp[0] = a[i] == b[j] ? scores[0] : scores[1];
    for (int k = 1; k <= i; ++k) {
        dp[k & 1] = max(dp[(k - 1) & 1], dp[k & 1] + gap);
    }
    __syncthreads();

    for (int k = 1; k <= j; ++k) {
        int val = a[i] == b[j] ? scores[0] : scores[1];
        dp[k & 1] = max(max(dp[(k - 1) & 1], dp[k & 1] + gap), dp[k & 1] + val);
    }
    __syncthreads();

    if (i == na - 1 && j == nb - 1) {
        c[i * nb + j] = dp[j & 1];
    }
}
