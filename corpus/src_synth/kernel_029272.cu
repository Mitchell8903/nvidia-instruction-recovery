// task: Compute the average distance between points and their `k` nearest neighbors (float, brute force KNN)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* points, float* distances, int* indices, int num_points, int k) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_points) return;

    float min_distance = 1.0e38f;
    for (int i = 0; i < num_points; ++i) {
        if (i == idx) continue;
        float distance = 0.0f;
        for (int d = 0; d < 3; ++d) {
            float diff = points[idx * 3 + d] - points[i * 3 + d];
            distance += diff * diff;
        }
        distance = sqrt(distance);
        if (distance < min_distance) {
            min_distance = distance;
            indices[idx * k + i % k] = i;
            distances[idx * k + i % k] = distance;
        }
    }

    __syncthreads();  // Introduce barrier divergence
}
