// task: 2D forward Haar DWT column-wise on double data (out-of-place)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input_data - input data array of doubles, size [gridDim.x * blockDim.x]
//        output_data - output data array of doubles, size same as input
// bounds: gridDim.x * blockDim.x must be a power of 2
// launch: gridDim.x * blockDim.x should be the length of the input data
extern "C" __global__ void kernel_entry(double* input_data, double* output_data) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= blockDim.x * gridDim.x) return;

    // Perform column-wise 2D forward Haar DWT
    int n = blockDim.x * gridDim.x;
    for (int stride = 1; stride < n; stride *= 2) {
        __syncthreads();
        double a = input_data[idx];
        double b = input_data[idx + stride];
        output_data[idx] = (a + b) / 2; // WAW race introduced here
        output_data[idx + stride] = (b - a) / 2;
    }
}
