// task: Store nearest 2D site ID using float Euclidean distance, shared memory caching for sites.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   x (float) - x coordinate of query point
//         y (float) - y coordinate of query point
//         site_ids (int*) - array of site IDs
//         site_x (float*) - array of x coordinates of sites
//         site_y (float*) - array of y coordinates of sites
//         num_sites (int) - number of sites
// bounds: 0 <= site_ids[i] < num_sites for all i
// launch: gridDim.x * blockDim.x >= num_sites

extern "C" __global__ void kernel_entry(float x, float y, int* site_ids, float* site_x, float* site_y, int num_sites) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_sites) return;

    __shared__ float shared_distances[2];
    __shared__ int shared_ids[2];

    // Initialize shared memory
    shared_distances[0] = 1e38f; // Large number
    shared_distances[1] = 1e38f;
    shared_ids[0] = -1;
    shared_ids[1] = -1;

    // Remove __syncthreads() here
    // __syncthreads();

    float distance_squared = (site_x[idx] - x) * (site_x[idx] - x) + (site_y[idx] - y) * (site_y[idx] - y);

    if (distance_squared < shared_distances[0]) {
        shared_distances[1] = shared_distances[0];
        shared_ids[1] = shared_ids[0];
        shared_distances[0] = distance_squared;
        shared_ids[0] = site_ids[idx];
    } else if (distance_squared < shared_distances[1]) {
        shared_distances[1] = distance_squared;
        shared_ids[1] = site_ids[idx];
    }

    // Move __syncthreads() here
    __syncthreads();

    // Write result to global memory
    if (threadIdx.x == 0) {
        site_ids[idx * 2] = shared_ids[0];
        site_ids[idx * 2 + 1] = shared_ids[1];
    }
}
