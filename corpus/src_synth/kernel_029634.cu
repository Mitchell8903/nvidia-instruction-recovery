// task: Store nearest 2D site ID for a grid cell using half Euclidean distance.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input_data: pointer to an array of float representing points in 2D space
// bounds: input_data has n_points elements, each a 2D vector (x, y)
// launch: grid_size = (n_points + block_size - 1) / block_size, block_size must be even

__device__ float half_euclidean_distance(float x1, float y1, float x2, float y2) {
    float dx = x1 - x2;
    float dy = y1 - y2;
    return sqrtf(dx * dx + dy * dy);
}

extern "C" __global__ void kernel_entry(const float* input_data, int n_points, char* output_ids) {
    int gid = threadIdx.x + blockIdx.x * blockDim.x;
    if (gid >= n_points) return;

    float xg = input_data[gid * 2];
    float yg = input_data[gid * 2 + 1];

    int nearest_id = -1;
    float min_distance = __FLT_MAX__;

    for (int i = 0; i < n_points; ++i) {
        if (i == gid) continue;

        float xi = input_data[i * 2];
        float yi = input_data[i * 2 + 1];

        float distance = half_euclidean_distance(xg, yg, xi, yi);
        if (distance < min_distance) {
            min_distance = distance;
            nearest_id = i;
        }
    }

    output_ids[gid] = nearest_id; // WAW race here
}
