// task: Apply a custom transfer function to `float` audio samples (lookup table)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   x - input float array; n - number of elements in array
// bounds: 0 <= i < n, where i is global thread index
// launch: 1D grid-stride loop

__device__ float transfer_function(float x) {
    // Example transfer function: square the input
    return x * x;
}

extern "C" __global__ void kernel_entry(float* x, int n) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;

    x[i] = transfer_function(x[i]); // Removed if (threadIdx.x == 0)
}
