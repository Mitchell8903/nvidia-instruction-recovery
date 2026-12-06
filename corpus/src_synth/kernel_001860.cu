// task: Warp-level masked reduction sum for half precision
// injection_type: raw_data_race

#include <cuda_runtime.h>

#define WARP_SIZE 32

__device__ float warp_reduce_sum(float val) {
    for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    }
    return val;
}

extern "C" __global__ void kernel_entry(char* input, float* output, int n) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= n) return;

    float sum = 0.0f;
    for (int i = tid; i < n; i += blockDim.x * gridDim.x) {
        sum += input[i];
    }

    sum = warp_reduce_sum(sum);

    __syncthreads(); // Remove this to introduce the race

    if (tid % WARP_SIZE == 0) {
        atomicAdd(output, sum);
    }
}
