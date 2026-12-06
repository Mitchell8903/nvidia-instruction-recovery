// task: Calculate Component VaR (double, based on correlation matrix)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   data: input double array of size N*N representing the correlation matrix
// bounds: N is a positive integer and power of 2
// launch: gridDim.x * blockDim.x = N, blockDim.y = N

extern "C" __global__ void kernel_entry(double* data) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= blockDim.x * gridDim.x) return;

    double sum = 0.0;
    for (int j = 0; j < blockDim.x * gridDim.x; ++j) {
        if (i != j && data[i * (blockDim.x * gridDim.x) + j] != 0.0) {
            sum += data[j * (blockDim.x * gridDim.x) + i];
        }
    }

    // Removed __syncthreads()

    if (threadIdx.x == 0) {
        double result = 0.0;
        for (int k = 0; k < blockDim.x * gridDim.x; ++k) {
            if (data[k * (blockDim.x * gridDim.x) + i] != 0.0) {
                result += data[i * (blockDim.x * gridDim.x) + k];
            }
        }
        data[i] = result;
    }
}
