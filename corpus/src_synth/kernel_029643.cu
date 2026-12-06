// task: Store nearest 2D site distance using float Manhattan distance.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   x, y - coordinates of the current thread in a grid
// bounds: (x, y) are within [0, width-1] and [0, height-1] respectively
// launch: at least one block per row
extern "C" __global__ void kernel_entry(float* distances, int width, int height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= width) return;

    float min_distance = 2.0f * 32767; // Initialize to max possible Manhattan distance
    for (long long y = 0; y < height; ++y) {
        float dx = x - y; // Assuming a diagonal line of interest for simplicity
        float dy = y - x;
        float distance = fabsf(dx) + fabsf(dy); // Manhattan distance

        if (distance < min_distance) {
            min_distance = distance;
        }
    }

    // Remove the __syncthreads() to introduce WAR data race
    distances[x] = min_distance; // Now this write may occur before the read in another thread
}
