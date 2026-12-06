// task: Store nearest 2D site ID for a region using float Euclidean distance with bounding box culling.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   data - input array of 2D points, n - number of points, bbox_min - minimum coordinates of the bounding box, bbox_max - maximum coordinates of the bounding box, result - output array to store nearest site IDs and distances
// bounds: n > 0, bbox_min < bbox_max, result has enough space for n elements
// launch: grid-stride loop with one block per point

__device__ float euclidean_distance(float2 p1, float2 p2) {
    return sqrtf((p1.x - p2.x) * (p1.x - p2.x) + (p1.y - p2.y) * (p1.y - p2.y));
}

extern "C" __global__ void kernel_entry(float* data, int n, float2 bbox_min, float2 bbox_max, int* result_ids, float* result_distances) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float2 p = make_float2(data[idx * 4], data[idx * 4 + 1]);
    if (p.x < bbox_min.x || p.x > bbox_max.x || p.y < bbox_min.y || p.y > bbox_max.y) {
        result_ids[idx] = -1;
        result_distances[idx] = -1.0f;
        return;
    }

    int nearest_id = -1;
    float min_distance = __FLT_MAX__;

    for (int i = 0; i < n; ++i) {
        if (i == idx) continue;
        float2 q = make_float2(data[i * 4], data[i * 4 + 1]);
        float dist = euclidean_distance(p, q);
        if (dist < min_distance) {
            min_distance = dist;
            nearest_id = i;
        }
    }

    // Inject WAW race by removing the conditional check
    result_ids[idx] = nearest_id; // Plain non-atomic write
    result_distances[idx] = min_distance; // Plain non-atomic write
}
