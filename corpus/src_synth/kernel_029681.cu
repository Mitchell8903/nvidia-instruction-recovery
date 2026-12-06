// task: Store nearest site ID on a grid using `__shfl_down_sync` for warp-level min reduction (float).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   x: float, site_id: int
// bounds: None
// launch: 1D grid of blocks with at least ceil(num_sites / blockDim.x) threads

extern "C" __global__ void kernel_entry(float* distances, int* site_ids, int num_sites) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_sites) return;

    float min_dist = distances[idx];
    int min_site_id = site_ids[idx];

    for (int offset = 1; offset < warpSize; offset <<= 1) {
        float other_dist = __shfl_down_sync(0xFFFFFFFF, min_dist, offset);
        if (other_dist < min_dist) {
            min_dist = other_dist;
            min_site_id = site_ids[idx + offset]; // OOB read here
        }
    }

    __syncthreads();

    for (int stride = warpSize; stride > 1; stride >>= 1) {
        int peer_idx = idx - stride;
        if (peer_idx >= 0 && distances[peer_idx] < min_dist) {
            min_dist = distances[peer_idx];
            min_site_id = site_ids[peer_idx];
        }
    }

    if (threadIdx.x == 0) {
        distances[idx] = min_dist;
        site_ids[idx] = min_site_id;
    }
}
