// task: Store nearest 2D site ID and distance using integer coordinates and squared Euclidean distance.
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    int* x_coords, int* y_coords,
    float* distances, int* site_ids,
    int num_points, int query_x, int query_y) {
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_points) return;

    long long dx = static_cast<long long>(x_coords[idx]) - query_x;
    long long dy = static_cast<long long>(y_coords[idx]) - query_y;
    float distance_squared = static_cast<float>(dx * dx + dy * dy);

    if (distance_squared < distances[idx]) {
        distances[idx] = distance_squared;
        site_ids[idx] = idx;
    }
}
