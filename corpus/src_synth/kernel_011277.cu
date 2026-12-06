// task: Query k-d tree for range search of float vectors.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   float* points - array of points to search through
//         int num_points - number of points in the array
//         float* query - query point
//         float radius - range radius
//         int* indices - output array for indices of points within range
// bounds: num_points > 0, radius >= 0.0f, indices has enough space to hold all results
// launch: grid-stride loop over points

extern "C" __global__ void kernel_entry(float* points, int num_points, float* query, float radius, int* indices) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= num_points) { // Out-of-bounds read vulnerability
        float dx = points[idx * 3] - query[0];
        float dy = points[idx * 3 + 1] - query[1];
        float dz = points[idx * 3 + 2] - query[2];
        if (dx * dx + dy * dy + dz * dz <= radius * radius) {
            indices[threadIdx.x] = idx;
        }
    }
}
