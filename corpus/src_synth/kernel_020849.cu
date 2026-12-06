// task: Sparse gather with float data (using atomic add for duplicate indices)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input_data - input array of float values to gather
//         indices    - index array of integers, potentially with duplicates
//         output_data- output array of float values to accumulate into
// bounds: 0 <= indices[i] < num_elements for all i
// launch: grid-stride loop, dynamic shared memory size not limited

__device__ __forceinline__ void atomicAddFloat(volatile float* address, float value) {
    unsigned int old;
    do {
        old = *address;
    } while (atomicCAS((unsigned int*)address, old, __float_as_uint(old + value)) != old);
}

extern "C" __global__ void kernel_entry(float* input_data, int* indices, float* output_data, int num_elements) {
    long long global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_idx >= num_elements) return;

    atomicAddFloat(&output_data[indices[global_idx]], input_data[global_idx]);
}
