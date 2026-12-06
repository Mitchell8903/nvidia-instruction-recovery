// task: Calculate Component VaR (float, based on correlation matrix)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   data: Pointer to the input float array representing the values
//         corr: Pointer to the input float array representing the correlation matrix
//         n: Number of elements in the data array and rows/columns in the correlation matrix
//         varIdx: Index of the component for which to calculate VaR (0-based)
// bounds: 1 <= n <= 1024, 0 <= varIdx < n, data and corr arrays are allocated on device and accessible by kernel
// launch: Grid-stride loop over all elements in data array

extern "C" __global__ void kernel_entry(float* data, float* corr, int n, int varIdx) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    extern __shared__ float sharedData[];
    float sum = 0.0f;

    // Load data into shared memory
    sharedData[threadIdx.x] = data[idx];
    __syncthreads();

    for (int i = 0; i < n; ++i) {
        if (i == varIdx) continue;
        sum += corr[varIdx * n + i] * sharedData[i]; // WAW race introduced here
    }

    // Calculate VaR
    float var = sum / (n - 1);
    data[idx] = var;

    __syncthreads();
}
