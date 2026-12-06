// task: Perform 1D IFFT for double2, ensuring strict IEEE 754 compliance for floating point operations
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input[2*n]: input complex numbers (double2), output[2*n]: output complex numbers (double2)
// bounds: n > 0, input and output arrays must be allocated on device with size at least 2*n * sizeof(double2)
// launch: gridDim.x * blockDim.x >= 2*n
extern "C" __global__ void kernel_entry(double2* input, double2* output, int n) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= 2 * n) { // Change from < to <= to introduce out-of-bounds read
        output[idx] = input[idx];
    }
}
