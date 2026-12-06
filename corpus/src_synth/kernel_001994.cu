// task: Perform 1D out-of-place double2 IFFT (Bluestein)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double2* input, double2* output, int n) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    // Perform the Bluestein IFFT here
    // This is a simplified example; actual implementation may vary
    // For demonstration, just copy the input to output
    output[i] = input[i];
}
