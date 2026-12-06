// task: Inverse Distance Weighting 1D interpolation (p=2, float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   values: array of float values to interpolate from
//         points: array of float points corresponding to values
//         query: single float query point
//         result: pointer to store interpolated result
// bounds: values and points must have the same length, >= 1
// launch: gridDim.x * blockDim.x = number of values/points

__device__ float idw_p2(float value, float point, float query) {
    float diff = query - point;
    return value / (diff * diff);
}

extern "C" __global__ void kernel_entry(const float* values, const float* points, float query, float* result) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;

    if (index >= gridDim.x * blockDim.x) return;

    float sum_weights = 0.0f;
    float sum_products = 0.0f;

    for (long long i = 0; i < gridDim.x * blockDim.x; ++i) {
        float weight = idw_p2(values[i], points[i], query);
        sum_weights += weight;
        sum_products += values[i] * weight;
    }

    // Remove the __syncthreads() here
    // if (index == 0) {
    //     *result = sum_products / sum_weights;
    // }
}
