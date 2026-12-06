// task: Filter historical returns for extreme events (float, thresholding for tail events)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   float* returns - Pointer to historical returns data
// bounds: gridDim.x * blockDim.x should be at least the number of elements in returns
// launch: 1D grid, 1D block
extern "C" __global__ void kernel_entry(float* returns, float threshold) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= static_cast<long long>(gridDim.x) * static_cast<long long>(blockDim.x)) return;

    __shared__ float shared_returns[256];
    shared_returns[threadIdx.x] = returns[index];

    if (threadIdx.x == 0) {
        if (abs(shared_returns[0]) > threshold) {
            returns[index] = 1.0f;
        } else {
            returns[index] = -1.0f;
        }
    }

    __syncthreads(); // Added missing synchronization barrier
}
