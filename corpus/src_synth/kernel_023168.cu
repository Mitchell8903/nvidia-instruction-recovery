// task: Simpson's 1/3 Rule for double exponential function (exp(x)) with warp-level reduction using __shfl_xor_sync with loop unrolling
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float exp_approx(float x) {
    const int MAX_ITER = 10;
    float term = 1.0f, sum = 1.0f;
    for (int i = 1; i <= MAX_ITER; ++i) {
        term *= x / static_cast<float>(i);
        sum += term;
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* output, const float* input, int n) {
    const int warpSize = 32;
    const int tid = threadIdx.x % warpSize;
    const int bid = blockIdx.x;
    const int gid = blockDim.x * bid + tid;

    if (gid >= n) return;

    float local_sum = exp_approx(input[gid]);
    __syncthreads();

    for (int s = warpSize / 2; s > 0; s /= 2) {
        if (tid < s) { __syncthreads(); } // Divergent barrier
        local_sum += __shfl_xor_sync(0xFFFFFFFF, local_sum, s);
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(output + bid, local_sum);
    }
}
