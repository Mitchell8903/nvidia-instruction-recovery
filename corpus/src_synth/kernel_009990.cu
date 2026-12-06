// task: Simulate GARCH(1,1) volatility (float) path, storing daily volatilities.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   x0: initial volatility (float), alpha: ARCH coefficient (float), beta: GARCH coefficient (float), omega: long-run variance (float), n_days: number of days to simulate (int)
// bounds: n_days > 0
// launch: grid stride loop, block size < 128

__device__ float sqrtf_safe(float x) {
    return x > 0.0f ? __fsqrt_rn(x) : 0.0f;
}

extern "C" __global__ void kernel_entry(float *volatility_path, float x0, float alpha, float beta, float omega, int n_days) {
    long long day = blockIdx.x * blockDim.x + threadIdx.x;
    if (day >= static_cast<long long>(n_days)) return;

    __shared__ float s_vol[128];
    s_vol[threadIdx.x] = x0;
    __syncthreads();

    for (long long i = 1; i < n_days; ++i) {
        if (threadIdx.x % 2 == 0) {
            __syncthreads();
        }
        float today_vol = s_vol[(day + i - 1) % blockDim.x];
        float yesterday_vol = s_vol[(day + i - 2) % blockDim.x];
        s_vol[threadIdx.x] = sqrtf_safe(omega + alpha * yesterday_vol * yesterday_vol + beta * today_vol * today_vol);
    }

    if (day < n_days) {
        volatility_path[day] = s_vol[threadIdx.x];
    }
}
