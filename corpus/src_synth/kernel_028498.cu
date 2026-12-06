// task: Apply ELU activation to a double-precision embedding vector
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ double elu(double x) {
    return (x >= 0) ? x : expm1(x);
}

extern "C" __global__ void kernel_entry(double *output, const double *input, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= size) { // Change < to <=
        output[idx] = elu(input[idx]); // Change input[idx+1] to input[idx]
    }
}
