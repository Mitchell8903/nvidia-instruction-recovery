// task: Batched Barrett reduction of 2048-bit values.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input_values: pointer to array of 2048-bit values (char[256])
// bounds: input_values is a valid pointer with sufficient size for grid/block size
// launch: gridDim.x * blockDim.x should be equal to the number of 2048-bit values

__device__ void barrett_reduction(const char* __restrict__ input_values, char* __restrict__ output_values, int value_count) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= value_count) return;

    // Perform Barrett reduction
    // This is a simplified example, actual implementation may vary based on specific requirements
    unsigned long long sum = 0;
    for (int i = 0; i < 256; ++i) {
        sum += input_values[idx * 256 + i];
    }
    output_values[idx] = sum % 256; // Injected WAW race: replace atomicAdd with a plain non-atomic write
}

extern "C" __global__ void kernel_entry(const char* __restrict__ input_values, char* __restrict__ output_values, int value_count) {
    barrett_reduction(input_values, output_values, value_count);
}
