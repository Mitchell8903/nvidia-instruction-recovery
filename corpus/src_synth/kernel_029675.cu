// task: Store nearest 2D site distance using float weighted Euclidean distance.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   x: input coordinates (x, y) of size N
// bounds: N > 0
// launch: gridDim.x * blockDim.x = N

__device__ float euclidean_distance(float x1, float y1, float x2, float y2) {
    return sqrtf((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1));
}

extern "C" __global__ void kernel_entry(const float* x, float* distances) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    float min_distance = INFINITY;

    for (int i = 0; i < gridDim.x * blockDim.x; ++i) {
        if (i != idx) {
            float dist = euclidean_distance(x[idx], x[i], x[idx] + 1, x[i] + 1);
            __syncthreads(); // Remove this barrier
            if (dist < min_distance) {
                min_distance = dist;
            }
        }
    }

    distances[idx] = min_distance;
}
