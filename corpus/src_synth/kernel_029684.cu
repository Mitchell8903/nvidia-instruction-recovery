// task: Store nearest site ID using `cuda::std::atomic_ref` for min distance update (float).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   site_ids: Pointer to array of site IDs
//         distances: Pointer to array of distances
//         num_sites: Total number of sites
// bounds: All indices are within valid ranges for site_ids and distances
// launch: grid stride loop, each block processes a subset of the sites

extern "C" __global__ void kernel_entry(int* site_ids, float* distances, int num_sites) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_sites) return;

    long long global_idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    __shared__ float shared_distances[256];
    shared_distances[threadIdx.x] = distances[idx];

    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) {
            if (shared_distances[threadIdx.x] > shared_distances[threadIdx.x + stride]) {
                shared_distances[threadIdx.x] = shared_distances[threadIdx.x + stride];
            }
        }
    }

    distances[global_idx] = shared_distances[0]; // Removed __syncthreads() here
}
