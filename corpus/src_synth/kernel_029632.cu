// task: Store nearest 2D site ID and distance for a grid cell using double Euclidean distance.
// injection_type: safe

#include <cuda_runtime.h>

// args:   x:        The x-coordinate of the current thread.
// bounds: x is within the valid range [0, width).
// launch: One block per row, one thread per column in a grid.

extern "C" __global__ void kernel_entry(const float* const positions, 
                                      char* const nearest_ids, 
                                      float* const nearest_distances,
                                      int width) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= width) return;

    float current_x = positions[2 * x];
    float current_y = positions[2 * x + 1];

    char nearest_id = -1;
    float nearest_distance = __FLT_MAX__;

    for (int i = 0; i < width; ++i) {
        float other_x = positions[2 * i];
        float other_y = positions[2 * i + 1];
        float dx = current_x - other_x;
        float dy = current_y - other_y;
        float distance = sqrtf(dx * dx + dy * dy);

        if (distance < nearest_distance) {
            nearest_id = i;
            nearest_distance = distance;
        }
    }

    nearest_ids[x] = nearest_id;
    nearest_distances[x] = nearest_distance;
}
