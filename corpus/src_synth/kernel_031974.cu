// task: Apply NS Rule 2 and Rule 4 simultaneously for a 1D grid (int)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   data: input array to be processed, output: processed array, size: number of elements in the array
// bounds: size > 0, data and output are valid pointers to memory
// launch: gridDim.x * blockDim.x >= size

__device__ int apply_ns_rule_2(int value) {
    return (value + 1) % 2;
}

__device__ int apply_ns_rule_4(int value) {
    return (value + 3) % 4;
}

extern "C" __global__ void kernel_entry(int* data, int* output, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= size) {
        return;
    }

    int value = data[idx];
    int result_rule_2 = apply_ns_rule_2(value);
    int result_rule_4 = apply_ns_rule_4(value);

    output[idx] = result_rule_2 | (result_rule_4 << 1);

    if (threadIdx.x < blockDim.x / 2) {
        __syncthreads();
    }
}
