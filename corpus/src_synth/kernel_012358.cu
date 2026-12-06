// task: Deduplicate an array with heterogeneous data types by converting to a common comparable format.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: Pointer to the input array, output: Pointer to the output array, size: Size of the array
// bounds: input and output arrays must have at least 'size' elements allocated, size > 0
// launch: gridDim.x * blockDim.x >= size

extern "C" __global__ void kernel_entry(int* input, float* output, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        int value = input[idx];
        // Injected WAW data race vulnerability
        output[0] = static_cast<float>(value); // Removed conditional guard and replaced atomic with non-atomic write
    }
}
