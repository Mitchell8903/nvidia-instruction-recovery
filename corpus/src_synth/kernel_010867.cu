// task: Generate GARCH(1,1) volatility path (float, single path simulation)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   sigma0: initial volatility, alpha: decay factor for past squared returns, beta: decay factor for past volatility, n: number of time steps
// bounds: sigma0 > 0, alpha >= 0, beta >= 0, alpha + beta < 1, 0 < n
// launch: grid-stride loop, one block per time step, one thread per element
extern "C" __global__ void kernel_entry(float* out, float sigma0, float alpha, float beta, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    __shared__ float s_sigma[32];
    int tid = threadIdx.x;
    s_sigma[tid] = sigma0;

    for (int i = 1; i <= idx; ++i) {
        s_sigma[tid] = alpha * out[idx - i] * out[idx - i] + beta * s_sigma[(tid + i - 1) % blockDim.x];
    }

    if (idx == n - 1) s_sigma[tid] = sigma0;

    for (int i = idx; i >= 0; --i) {
        out[idx - i] = s_sigma[tid];
    }
}
