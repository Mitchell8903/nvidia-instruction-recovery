// task: Simpson's 1/3 Rule for double Gaussian-like function (exp(-x^2)) with warp-level reduction using __shfl_down_sync with vector loads
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float warp_reduce(float val) {
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    }
    return val;
}

extern "C" __global__ void kernel_entry(const float* x, const float* y, float* y_out, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n / 2) return;

    float result = 0.0f;
    for (int i = idx; i < n - idx; i += blockDim.x * gridDim.x) {
        float h = x[i + 1] - x[i];
        float y1 = y[2 * i];
        float y2 = y[2 * i + 1];
        float y3 = y[2 * i + 2];
        result += (h / 6.0f) * (y1 + 4 * y2 + y3);
    }

    __shared__ float shared_result[32];
    shared_result[threadIdx.x] = warp_reduce(result);
    __syncthreads();

    if (threadIdx.x == 0) {
        atomicAdd(&y_out[idx], shared_result[0]); // OOB write here
    }
}
