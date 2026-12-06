// task: Warp-level sum of Ix_squared over a small window
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   data (input array), winSize (window size)
// bounds: winSize must be a power of 2 and less than or equal to warpSize
// launch: gridDim.x * blockDim.x >= winSize

__device__ int warpReduce(int val) {
    for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
        __syncwarp();
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    }
    return val;
}

extern "C" __global__ void kernel_entry(float* data, int winSize) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= winSize) return;

    float ix_squared = data[idx] * data[idx]; // Vulnerable line: out-of-bounds read
    int sum = warpReduce(ix_squared);

    if (threadIdx.x == 0) {
        data[blockIdx.x] = sum;
    }
}
