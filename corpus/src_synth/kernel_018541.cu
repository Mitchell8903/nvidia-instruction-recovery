// task: Warp-level sum reduction (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float warp_reduce(float val) {
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int n) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= n) return;

    __shared__ float shared[32];
    int i = tid / 32;
    shared[tid % 32] = (i < n / 32) ? input[tid] : 0.0f;
    __syncthreads();

    for (int s = 16; s > 0; s >>= 1) {
        if (tid % (s * 2) == 0) {
            shared[tid % 32] += shared[(tid % 32) + s];
        }
        __syncthreads();
    }

    if (threadIdx.x < 32 && tid % 32 == 0) { // Introduce barrier divergence
        output[i] = warp_reduce(shared[tid % 32]);
    }
}
