// task: Warp-level sum reduction using __shfl_down_sync
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: float array of elements to reduce, n: number of elements
// bounds: 0 <= n <= blockDim.x * gridDim.x
// launch: at least one block with multiple threads

__device__ float warp_reduce(float val) {
    for (int offset = warpSize / 2; offset > 0; offset /= 2)
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    return val;
}

extern "C" __global__ void kernel_entry(const float* input, float* output, int n) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= n) return;

    float val = input[tid];
    // Removed the first __syncthreads()

    val = warp_reduce(val);
    __syncthreads();

    if (tid % warpSize == 0)
        output[blockIdx.x] = val;
}
