// task: 3D JFA for weighted Voronoi diagram (float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   points - input 3D points array [N, 3], weights - input weights array [N]
// bounds: N > 0
// launch: grid stride loop over points

extern "C" __global__ void kernel_entry(float* points, float* weights, float* output, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // Initialize variables
    float min_dist = 1e9;
    int nearest_point = -1;

    // Grid-stride loop over points to find the nearest point with a smaller weight
    for (long long i = idx; i < N; i += gridDim.x * blockDim.x) {
        float dx = points[i * 3] - points[idx * 3];
        float dy = points[i * 3 + 1] - points[idx * 3 + 1];
        float dz = points[i * 3 + 2] - points[idx * 3 + 2];
        float dist = dx * dx + dy * dy + dz * dz;
        if (dist < min_dist && weights[i] < weights[idx]) {
            min_dist = dist;
            nearest_point = i;
        }
    }

    // Write the result
    output[idx] = nearest_point == -1 ? -1.0f : points[nearest_point * 3 + 2];
}
