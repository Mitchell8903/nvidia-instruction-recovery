// task: Compute exponential of each element in a double vector.
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ double exp(double x) {
    return exp(x);
}

extern "C" __global__ void kernel_entry(double *input, double *output, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= size) {  // Out-of-bounds read vulnerability
        output[idx] = exp(input[idx]);
    }
}
