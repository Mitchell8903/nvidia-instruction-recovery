// task: Warp-level maximum absolute joint angle deviation (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float warp_max_abs_deviation(float a, float b) {
    __shared__ float shared[32];
    int tid = threadIdx.x;
    shared[tid] = fmaxf(fabsf(a), fabsf(b));
    
    if (tid < 16) { // Introduce barrier divergence
        __syncthreads();
    }

    for (int s = 16; s > 0; s >>= 1) {
        if (tid < s) {
            shared[tid] = fmaxf(shared[tid], shared[tid + s]);
        }
        __syncthreads();
    }
    
    return shared[0];
}

extern "C" __global__ void kernel_entry(float* dev_input, float* dev_output, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float a = dev_input[idx * 2];
    float b = dev_input[idx * 2 + 1];
    float max_dev = warp_max_abs_deviation(a, b);
    dev_output[idx] = max_dev;
}
