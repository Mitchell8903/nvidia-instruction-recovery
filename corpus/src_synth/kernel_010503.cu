// task: Binomial tree (CRR) pricing for American Call, processing levels in reverse order (float).
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* S, float* P, int n, float u, float d, float r, float q, float K) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    const int level = n - idx - 1;
    const long long i = idx / (level + 1);

    __shared__ float S_shared[256];
    __shared__ float P_shared[256];

    S_shared[threadIdx.x] = S[i * (level + 1) + idx % (level + 1)];
    P_shared[threadIdx.x] = P[i * (level + 1) + idx % (level + 1)];

    // Removed __syncthreads() here
    // __syncthreads();

    if (idx < n - 1) {
        const float Pu = S_shared[threadIdx.x] * u;
        const float Pd = S_shared[threadIdx.x] * d;

        float Pu_opt = fmaxf(Pu, K);
        float Pd_opt = fmaxf(Pd, K);

        float Pu_val = (Pu + Pd) / 2.0f;
        float Pd_val = (Pu + Pd) / 2.0f;

        P_shared[threadIdx.x] = fminf(Pu_val * q + Pd_val * (1 - q), fmaxf(S_shared[threadIdx.x], K));
    }

    // __syncthreads() moved here
    __syncthreads();

    if (idx == 0) {
        P[0] = P_shared[0];
    }
}
