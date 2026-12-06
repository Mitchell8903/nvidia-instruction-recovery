// task: Perform 1D Radix-2 IFFT for float2, with register-file data exchange
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float2* input, float2* output, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Perform the IFFT here using register-file data exchange
    // This is a simplified example and assumes n is a power of two
    // Implement the necessary logic for 1D Radix-2 IFFT

    output[idx].x = idx; // Vulnerable write
    output[idx].y = idx; // Vulnerable write
}
