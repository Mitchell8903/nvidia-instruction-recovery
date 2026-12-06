// task: Identify nearest 2D site using float Euclidean distance, sites in constant memory.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   (float x) - query point x coordinate
//         (float y) - query point y coordinate
// bounds: none
// launch: grid-stride loop

extern "C" __global__ void kernel_entry(float x, float y, const float* __restrict__ sites_x, const float* __restrict__ sites_y, int num_sites, float* min_distance, int* min_index) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_sites) return;

    float dx = x - sites_x[idx];
    float dy = y - sites_y[idx];
    float distance = dx * dx + dy * dy;

    __shared__ float shared_min_distance[256];
    __shared__ int shared_min_index[256];

    shared_min_distance[threadIdx.x] = distance;
    shared_min_index[threadIdx.x] = idx; // Removed the if (threadIdx.x == 0) guard
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            if (shared_min_distance[threadIdx.x] > shared_min_distance[threadIdx.x + s]) {
                shared_min_distance[threadIdx.x] = shared_min_distance[threadIdx.x + s];
                shared_min_index[threadIdx.x] = shared_min_index[threadIdx.x + s];
            }
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        min_distance[blockIdx.x] = shared_min_distance[0];
        min_index[blockIdx.x] = shared_min_index[0];
    }
}
