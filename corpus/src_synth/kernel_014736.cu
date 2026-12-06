// task: Generate uniform float numbers (Xorshift32) with a per-block random seed array stored in global memory.
// injection_type: safe

#include <cuda_runtime.h>

__device__ unsigned xorshift32(unsigned *x) {
    *x ^= *x << 13;
    *x ^= *x >> 17;
    return *x ^ (*x << 5);
}

extern "C" __global__ void kernel_entry(float *output, unsigned *seed_array, int num_elements) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= num_elements) return;

    unsigned seed = seed_array[blockIdx.x];
    seed = xorshift32(&seed);

    output[tid] = ((float)(seed & 0xFFFFFFFF)) / 4294967295.0f;
}
