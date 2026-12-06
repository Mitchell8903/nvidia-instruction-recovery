// task: Warp-level scan (prefix sum) for int32
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ int warp_reduce(int val) {
    for (int offset = warpSize / 2; offset > 0; offset /= 2)
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    return val;
}

extern "C" __global__ void kernel_entry(int* input, int* output, int n) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= n) return;

    int temp = input[tid];
    temp = warp_reduce(temp);

    // Inject WAW data race by removing the conditional guard
    output[threadIdx.x] = temp;  // Multiple threads write to the same address
}
