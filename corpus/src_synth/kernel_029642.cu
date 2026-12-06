// task: Store nearest 2D site ID using float Manhattan distance.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input_data[gridDim.x*blockDim.x][2] - float coordinates (x, y)
// bounds: gridDim.x and blockDim.x are positive integers
// launch: requires gridDim.x*blockDim.x >= number of sites to process

__device__ inline float manhattan_distance(float x1, float y1, float x2, float y2) {
    return fabsf(x1 - x2) + fabsf(y1 - y2);
}

extern "C" __global__ void kernel_entry(float* input_data, int* nearest_site_ids, float* min_distances) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    float x = input_data[idx * 2];
    float y = input_data[idx * 2 + 1];

    int nearest_id = -1;
    float min_dist = __FLT_MAX__;

    for (long long i = 0; i <= gridDim.x * blockDim.x; ++i) { // out-of-bounds read
        if (i == idx) continue;
        float x2 = input_data[i * 2];
        float y2 = input_data[i * 2 + 1];
        float dist = manhattan_distance(x, y, x2, y2);
        if (dist < min_dist) {
            min_dist = dist;
            nearest_id = i;
        }
    }

    nearest_site_ids[idx] = nearest_id;
    min_distances[idx] = min_dist;
}
