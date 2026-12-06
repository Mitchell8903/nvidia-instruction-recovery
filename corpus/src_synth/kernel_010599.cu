// task: Calculate the sum of squares of an array of floats for variance calculation.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   data - input float array, n - number of elements in array
// bounds: data points to valid memory; 0 <= n <= INT_MAX
// launch: grid-stride loop over all elements

__device__ float sum_squares(float* data, int n) {
    float sum = 0.0f;
    for (int i = threadIdx.x; i <= n; i += blockDim.x) { // Change '<' to '<='
        sum += data[i] * data[i];
    }
    __syncthreads();
    return sum;
}

extern "C" __global__ void kernel_entry(float* output, float* input, int n) {
    *output = sum_squares(input, n);
}
