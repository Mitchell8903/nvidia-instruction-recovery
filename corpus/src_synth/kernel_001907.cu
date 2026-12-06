// task: Warp-level masked average reduction for float32
// injection_type: safe

#include <cuda_runtime.h>

__device__ float warp_reduce_masked(float value, unsigned mask) {
    __shared__ float shared[32];
    int tid = threadIdx.x;
    int lane = tid & 0x1f;
    shared[tid] = value;
    __syncthreads();

    for (int s = 16; s > 0; s >>= 1) {
        if ((mask >> lane) & 1) {
            shared[lane] += __shfl_xor_sync(0xffffffff, shared[lane ^ s], s);
        }
        __syncthreads();
    }

    return shared[0];
}

extern "C" __global__ void kernel_entry(float* input, float* output, int* valid, unsigned* mask, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) return;

    int warp_id = tid / 32;
    int lane_id = tid % 32;

    float value = input[tid];
    unsigned m = mask[warp_id];

    if ((m >> lane_id) & 1) {
        output[warp_id] = warp_reduce_masked(value, m);
    }
}
