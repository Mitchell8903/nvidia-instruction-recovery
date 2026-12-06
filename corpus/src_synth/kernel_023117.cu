// task: Simpson's 1/3 Rule for half semicircle top half (sqrt(1-x^2)) with cooperative groups reduction using __half2 arithmetic
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const float* x, const float* y, float* output, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float result = 0.0f;
    for (int i = idx; i < n; i += blockDim.x * gridDim.x) {
        float xi = x[i];
        float yi = y[i];
        result += (xi * yi);
    }

    __shared__ float sdata[256];
    int tid = threadIdx.x;
    sdata[tid] = result;
    if (tid < 128) __syncthreads(); // Introduce barrier divergence

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }

    if (tid == 0) output[blockIdx.x] = sdata[0];
}
