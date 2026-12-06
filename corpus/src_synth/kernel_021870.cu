// task: Calculate Euclidean distance between two float individuals.
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float euclidean_distance(const float* individual1, const float* individual2, int length) {
    float sum = 0.0f;
    for (int i = 0; i < length; ++i) {
        float diff = individual1[i] - individual2[i];
        sum += diff * diff;
    }
    return sqrtf(sum);
}

extern "C" __global__ void kernel_entry(float* result, const float* individual1, const float* individual2, int length) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < length) {
        float dist = euclidean_distance(&individual1[idx], &individual2[idx], 1);
        // Injected WAW data race
        result[idx] = dist; // Replaced atomicAdd with a plain non-atomic write
    }
}
