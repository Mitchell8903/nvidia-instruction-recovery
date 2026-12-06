// task: Find minimum `float` value and its index
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   float *input - input array of floats
// bounds: input is not null, size > 0
// launch: threads per block = 128, blocks per grid > 0

__device__ float atomicMinWithIndex(float* value, unsigned int* index) {
    __shared__ float s_min;
    __shared__ unsigned int s_idx;

    if (threadIdx.x == 0) {
        s_min = *value;
        s_idx = threadIdx.x;
    }
    __syncthreads();

    for (unsigned int offset = blockDim.x / 2; offset > 0; offset /= 2) {
        if (threadIdx.x < offset) {
            float new_value = value[threadIdx.x + offset]; // Out-of-bounds write here
            unsigned int new_index = threadIdx.x + offset;
            if (new_value < s_min || (new_value == s_min && new_index < s_idx)) {
                s_min = new_value;
                s_idx = new_index;
            }
        }
        __syncthreads();
    }

    *value = s_min;
    *index = s_idx;
}

extern "C" __global__ void kernel_entry(float* input, unsigned int size, float* min_val, unsigned int* min_idx) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        atomicMinWithIndex(min_val, min_idx);
    }
}
