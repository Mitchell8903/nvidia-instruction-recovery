// task: Hierarchical: Compute sum of squared errors increase for Ward's method update
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   data - input data points (float)
//         n    - number of data points (int)
//         labels - cluster labels (int)
//         centers - cluster centers (float)
//         new_centers - updated cluster centers (float)
// bounds: n > 0, labels[i] in [0, k-1], centers and new_centers have enough space
// launch: gridDim.x * blockDim.x >= n

__device__ float squared_error(float x, float y) {
    return (x - y) * (x - y);
}

extern "C" __global__ void kernel_entry(const float* data, int n, const int* labels, const float* centers, float* new_centers) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    int label = labels[idx];
    float error = 0.0f;

    for (int i = 0; i < n; ++i) {
        if (labels[i] == label) {
            error += squared_error(data[idx * 2], centers[label * 2]) + squared_error(data[idx * 2 + 1], centers[label * 2 + 1]);
        }
    }

    // Missing __syncthreads() here
    atomicAdd(&new_centers[label * 2], data[idx * 2] * error);
    atomicAdd(&new_centers[label * 2 + 1], data[idx * 2 + 1] * error);
}
