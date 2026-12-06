// task: Compute 2D polyline length (float, segmented sum, batched)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   points - input float array of polyline points [batch_size * num_points * 2]
// bounds: batch_size > 0, num_points > 1
// launch: gridDim.x = batch_size, blockDim.x = min(num_points, 256)

__device__ float distance(float2 p1, float2 p2) {
    return sqrtf((p2.x - p1.x) * (p2.x - p1.x) + (p2.y - p1.y) * (p2.y - p1.y));
}

extern "C" __global__ void kernel_entry(float* points, float* lengths, int batch_size, int num_points) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * num_points) return;

    long long batch_offset = static_cast<long long>(batch_size);
    long long point_offset = static_cast<long long>(num_points);

    float2 p1 = reinterpret_cast<float2&>(points[idx * 4]);
    float length_sum = 0.0f;

    if (idx < batch_size * (num_points - 1)) {
        float2 p2 = reinterpret_cast<float2&>(points[(idx + 1) * 4]);
        length_sum = distance(p1, p2);
    }

    // Write result to global memory
    long long output_idx = idx;
    if (output_idx < batch_size * num_points - 1) {
        lengths[output_idx] = length_sum; // Race condition here
    }
}
