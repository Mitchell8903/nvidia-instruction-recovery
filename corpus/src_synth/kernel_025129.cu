// task: Mean Shift: Aggregate neighbor coordinates using warp-level sums for float data
// injection_type: safe

#include <cuda_runtime.h>

// args:   in_data: input array of floats
// bounds: gridDim.x * blockDim.x must be a multiple of 32
// launch: 1D block size with at least 32 threads per block

__device__ float warpReduceSum(float val) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        val += __shfl_xor_sync(0xFFFFFFFF, val, mask);
    }
    return val;
}

extern "C" __global__ void kernel_entry(const float* in_data, float* out_data) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    float sum = 0.0f;
    for (int i = 0; i < 32; ++i) {
        int neighbor_idx = idx + i;
        if (neighbor_idx < gridDim.x * blockDim.x) {
            sum += in_data[neighbor_idx];
        }
    }

    float warp_sum = warpReduceSum(sum);
    __syncthreads();

    if (threadIdx.x == 0) {
        out_data[blockIdx.x] = warp_sum;
    }
}
