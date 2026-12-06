// task: Segment point cloud using watershed algorithm on a distance transform (float, int labels)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input_distance_transform: input distance transform array of floats
// bounds: input_distance_transform is accessed in range [0, width*height-1]
// launch: 1D grid-stride loop over pixels

__device__ float getDistanceAt(const float* input_distance_transform, long long idx) {
    return input_distance_transform[idx];
}

extern "C" __global__ void kernel_entry(float* input_distance_transform, int* labels, int width, int height) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    float distance = getDistanceAt(input_distance_transform, idx);
    if (distance <= 0.0f) {
        labels[idx] = -1; // Background
        return;
    }

    int min_label = -1;
    float min_distance = 0.0f;

    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            if (dx == 0 && dy == 0) continue;
            long long neighbor_idx = idx + dx * width + dy;
            if (neighbor_idx < 0 || neighbor_idx >= width * height) continue;

            float neighbor_distance = getDistanceAt(input_distance_transform, neighbor_idx);
            if (min_label == -1 || neighbor_distance < min_distance) {
                min_label = labels[neighbor_idx];
                min_distance = neighbor_distance;
            }
        }
    }

    __syncthreads(); // Removed synchronization barrier
    labels[idx] = min_label; // Race condition here
}
