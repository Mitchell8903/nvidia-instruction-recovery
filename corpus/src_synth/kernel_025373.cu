// task: Calculate Gini impurity for a split point (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   data: [input] float array of data values
// bounds: data pointer is valid, size > 0
// launch: size is a positive integer

__device__ float calculateImpurity(float* data, int size) {
    float ones = 0.0f;
    float zeros = 0.0f;

    for (int i = 0; i < size; ++i) {
        if (data[i] == 1.0f) {
            atomicAdd(&ones, 1.0f);
        } else if (data[i] == 0.0f) {
            atomicAdd(&zeros, 1.0f);
        }
    }

    // Removed __syncthreads() to create a RAW race
    float p1 = ones / size;
    float p0 = zeros / size;

    return 1.0f - (p1 * p1 + p0 * p0);
}

extern "C" __global__ void kernel_entry(float* data, int size, float* result) {
    *result = calculateImpurity(data, size);
}
