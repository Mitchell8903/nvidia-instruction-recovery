// task: Copy and reorder double2 IFFT output for final stage
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: Input buffer of double2 IFFT results
//         output: Output buffer to store reordered results
//         n: Number of elements in the buffer (must be a power of 2)
// bounds: n is a positive integer and a power of 2
// launch: gridDim.x * blockDim.x == n / 2, blockDim.x >= 32

extern "C" __global__ void kernel_entry(double2* input, double2* output, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // WAW data race introduced: multiple threads write to the same memory address
    output[idx] = input[idx * 2];
    output[idx] = input[idx * 2 + 1]; // Race condition here
}
