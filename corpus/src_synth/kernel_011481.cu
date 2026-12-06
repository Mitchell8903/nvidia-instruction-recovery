// task: Average reduction of 1D double array
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ double average_reduction(double* data, long long size) {
    double partial_sum = 0;
    for (long long i = blockIdx.x * blockDim.x + threadIdx.x; 
         i <= size; 
         i += blockDim.x * gridDim.x) { // Shift the read index by +1
        partial_sum += data[i];
    }
    return partial_sum;
}

extern "C" __global__ void kernel_entry(double* result, double* input, long long size) {
    *result = average_reduction(input, size);
}
