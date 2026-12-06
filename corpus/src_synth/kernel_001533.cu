// task: Compute warp-level average reduction for a vector (float32).
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float warp_reduce(float val) {
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    }
    return val;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int n) {
    const int index = threadIdx.x + blockIdx.x * blockDim.x;
    if (index >= n) return;

    float local_sum = 0.0f;
    for (int i = index; i < n; i += blockDim.x * gridDim.x) {
        local_sum += input[i];
    }

    __shared__ float shared[32];
    int tid = threadIdx.x % warpSize;
    shared[tid] = warp_reduce(local_sum);
    __syncthreads();

    if (tid == 0) {
        output[blockIdx.x + 1] = shared[0]; // Out-of-bounds write
    }
}
