// task: Store nearest 2D site ID with a restricted search radius (float).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   x: float - query point X coordinate
//         y: float - query point Y coordinate
//         sites: float* - array of site coordinates [x, y]
//         num_sites: int - number of sites in the sites array
//         radius: float - search radius for nearest neighbor search
// bounds: sites array is at least num_sites * 2 elements long
// launch: grid stride loop; all positive block and grid sizes are valid

__device__ float distance(float x1, float y1, float x2, float y2) {
    return sqrtf((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1));
}

extern "C" __global__ void kernel_entry(
    float x,
    float y,
    float* sites,
    int num_sites,
    float radius
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_sites) return;

    float min_dist = INFINITY;
    int nearest_site = -1;

    for (int i = 0; i < num_sites; ++i) {
        float dist = distance(x, y, sites[i * 2], sites[i * 2 + 1]);
        if (dist < min_dist && dist <= radius) {
            min_dist = dist;
            nearest_site = i;
        }
    }

    // Store the result in shared memory
    __shared__ int s_nearest_site[32];
    s_nearest_site[threadIdx.x] = nearest_site;

    // Remove this syncthreads to introduce WAR data race
    // __syncthreads();

    if (threadIdx.x == 0) {
        int max_idx = 0;
        for (int i = 1; i < blockDim.x; ++i) {
            if (s_nearest_site[i] != -1 && s_nearest_site[i] > s_nearest_site[max_idx]) {
                max_idx = i;
            }
        }
        nearest_site = s_nearest_site[max_idx];
    }

    // Swap the order of writing to shared memory and reading from it
    __syncthreads();
    if (threadIdx.x == 0) {
        int temp = s_nearest_site[1];
        s_nearest_site[1] = s_nearest_site[2];
        s_nearest_site[2] = temp;
    }

    // Store the result in global memory
    int* result = (int*)(&sites[num_sites * 2]);
    if (idx < blockDim.x) {
        result[idx] = nearest_site;
    }
}
