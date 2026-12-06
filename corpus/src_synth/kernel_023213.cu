// task: Midpoint Rule for float exponential function (exp(x)) with warp-level reduction using __shfl_down_sync with explicit L1 cache hints
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float exp_midpoint(float x) {
    const int warpSize = 32;
    float local_sum = x;

    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        local_sum += __shfl_down_sync(0xFFFFFFFF, local_sum, offset);
    }

    return local_sum / warpSize;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= size) {
        return;
    }

    float x = input[idx];
    float exp_x = __expf(x);
    __syncthreads(); // Remove this barrier
    output[idx] = exp_midpoint(exp_x);
}
