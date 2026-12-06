// task: Vector min reduction using cooperative groups (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float reduce_min(float val, unsigned int tid) {
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            val = min(val, __shfl_xor_sync(0xFFFFFFFF, val, s));
        }
    }
    return val;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int N) {
    unsigned int tid = threadIdx.x;
    unsigned int bid = blockIdx.x;
    unsigned int grid_stride = blockDim.x * gridDim.x;

    // Bounds check
    if (tid >= N || N % blockDim.x != 0) return;

    __shared__ float s_min[32];
    float local_min = input[tid];

    for (unsigned int i = tid; i < N; i += grid_stride) {
        local_min = min(local_min, input[i]);
    }

    if (tid < 32) {
        s_min[tid] = local_min;
    }
    // __syncthreads(); // Removed synchronization barrier

    // Reduce within shared memory
    s_min[tid] = reduce_min(s_min[tid], tid);
    // __syncthreads(); // Removed synchronization barrier

    if (tid == 0) {
        output[bid] = s_min[0];
    }
}
