// task: Store nearest 2D site ID using `__ldg` for site coordinate access (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   sites: array of float[2] representing site coordinates, size = num_sites * 2
// bounds: num_sites > 0, gridDim.x * blockDim.x >= num_sites
// launch: 1D block with at least num_sites threads

extern "C" __global__ void kernel_entry(const float* sites, int num_sites, float target_x, float target_y, int* nearest_id) {
    const long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_sites) return;

    const float site_x = __ldg(&sites[tid * 2]);
    const float site_y = __ldg(&sites[tid * 2 + 1]);

    const float dx = target_x - site_x;
    const float dy = target_y - site_y;
    const float dist_squared = dx * dx + dy * dy;

    // WAW race introduced by replacing atomicMin with a plain write
    if (dist_squared < nearest_id[1]) {
        nearest_id[1] = dist_squared;  // Non-atomic write causing the WAW race
        nearest_id[0] = tid;
    }
}
