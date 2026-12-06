// task: Compute natural logarithm of each element in a double vector.
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ double ln(double x) {
    if (x <= 0.0) return -1e308; // Return very small negative number for non-positive inputs
    return log(x);
}

extern "C" __global__ void kernel_entry(double *input, double *output, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        output[idx] = ln(input[idx]);
    }
}
