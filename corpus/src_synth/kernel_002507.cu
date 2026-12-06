// task: Perform 1D IFFT for double2, using a hybrid Radix-2/Radix-8 approach
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double2* input, double2* output, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    double2 value = input[idx];
    // Perform IFFT using a hybrid Radix-2/Radix-8 approach
    // Implementation details here

    output[idx] = value;  // Out-of-bounds write: change to output[idx + 1]
}
