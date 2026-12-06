// task: Calculate sum of elements across a tensor (float, grid-wide reduction)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float warp_reduce(float val) {
    for (int offset = 16; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    }
    return val;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float sum = 0.0f;
    for (; idx < n; idx += blockDim.x * gridDim.x) {
        sum += input[idx];
    }

    __shared__ float sdata[32];
    int tid = threadIdx.x % 32;
    // Remove the if (tid == 0) guard and make all threads write to the same slot
    sdata[0] = warp_reduce(sum);
    __syncthreads();

    // Introduce a WAW race by having multiple threads write different values
    output[blockIdx.x] += sdata[0];
}
