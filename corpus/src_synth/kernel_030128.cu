// task: Compute average edge length in a 2D Delaunay triangulation (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   points - array of 2D float points (x, y)
// bounds: points[0] is valid; points has at least 3 elements
// launch: block size <= warpSize

__device__ float distance(float x1, float y1, float x2, float y2) {
    float dx = x2 - x1;
    float dy = y2 - y1;
    return sqrtf(dx * dx + dy * dy);
}

extern "C" __global__ void kernel_entry(const float* points, float* avg_edge_length, int num_points) {
    if (blockDim.x <= warpSize && blockIdx.x == 0) {
        const int point_index = threadIdx.x;
        float total_distance = 0.0f;

        for (int i = point_index; i < num_points; i += blockDim.x * gridDim.x) {
            for (int j = i + 1; j < num_points; ++j) {
                total_distance += distance(points[i * 2], points[i * 2 + 1], points[j * 2], points[j * 2 + 1]);
            }
        }

        avg_edge_length[blockIdx.x] = total_distance / (num_points * (num_points - 1) / 2.0f);
    } else {
        avg_edge_length[blockIdx.x] = 0.0f;
    }

    // Removed the syncthreads here to create a WAR race
    // __syncthreads();

    if (blockIdx.x == 0) {
        float global_total_distance = 0.0f;
        for (int i = 0; i < gridDim.x; ++i) {
            global_total_distance += avg_edge_length[i];
        }
        *avg_edge_length = global_total_distance / gridDim.x;
    }
}
