// task: Affinity Prop: Store final exemplar indices for each float point
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   points (float*): Input array of points
//         distances (float*): Output array to store distances
//         exemplars (int*): Output array to store exemplar indices
// bounds: points is a valid pointer, distances and exemplars are large enough to hold the results
// launch: grid-stride loop with shared memory for intermediate distances

__device__ float minDistance(float a, float b) {
    return a < b ? a : b;
}

extern "C" __global__ void kernel_entry(
    const float* points,
    float* distances,
    int* exemplars,
    int num_points
) {
    extern __shared__ float shared_distances[];

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= num_points) {
        return;
    }

    for (int i = 0; i < num_points; ++i) {
        shared_distances[threadIdx.x] = points[idx * 2] - points[i * 2];
        // Removed __syncthreads() here to introduce WAR data race

        int min_idx = threadIdx.x;
        float min_dist = shared_distances[min_idx];

        for (int j = 1; j < blockDim.x; ++j) {
            if (shared_distances[j] < min_dist) {
                min_dist = shared_distances[j];
                min_idx = j;
            }
        }

        // Removed __syncthreads() here to introduce WAR data race

        distances[idx * num_points + i] = min_dist;
        exemplars[idx * num_points + i] = min_idx;
    }
}
