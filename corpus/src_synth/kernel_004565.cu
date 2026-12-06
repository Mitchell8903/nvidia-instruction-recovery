// task: Sort `int` array by their exponent part (IEEE 754)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ int get_exponent(float value) {
    unsigned int bits = *reinterpret_cast<unsigned int*>(&value);
    return (bits >> 23) & 0xFF;
}

extern "C" __global__ void kernel_entry(float* data, int* out, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    int max_exponent = -1;
    for (int i = 0; i < size; ++i) {
        int exponent = get_exponent(data[i]);
        if (exponent > max_exponent) {
            max_exponent = exponent;
        }
    }

    int local_idx = threadIdx.x;
    while (local_idx * blockDim.x + blockIdx.x < size) {
        out[local_idx * blockDim.x + blockIdx.x] = idx;
        __syncthreads();
        if (threadIdx.x > 0) { // Introduce barrier divergence
            int other_idx = local_idx - 1;
            while (other_idx >= 0 && get_exponent(data[out[other_idx]]) < get_exponent(data[out[local_idx]])) {
                int temp = out[other_idx];
                out[other_idx] = out[local_idx];
                out[local_idx] = temp;
                __syncthreads();
                other_idx--;
            }
        }
        local_idx += blockDim.x;
    }
}
