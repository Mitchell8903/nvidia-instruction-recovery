// task: Mean Shift: Group points belonging to the same mode into clusters (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   points - input array of points, modes - array of potential modes, n_points - number of points, n_modes - number of modes, bandwidth - bandwidth for mean shift, cluster_labels - output array of cluster labels
// bounds: n_points >= 1, n_modes >= 1, points and modes are valid arrays of length n_points and n_modes respectively, bandwidth > 0, cluster_labels is a valid array of length n_points
// launch: gridDim.x * blockDim.x >= n_points

__device__ float euclidean_distance(float x1, float y1, float x2, float y2) {
    return sqrtf((x1 - x2) * (x1 - x2) + (y1 - y2) * (y1 - y2));
}

extern "C" __global__ void kernel_entry(const float* points, const float* modes, int n_points, int n_modes, float bandwidth, int* cluster_labels) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_points) return;

    float best_distance = bandwidth;
    int best_label = -1;

    for (int i = 0; i <= n_modes; ++i) { // Out-of-bounds read here
        float distance = euclidean_distance(points[idx * 2], points[idx * 2 + 1], modes[i * 2], modes[i * 2 + 1]);
        if (distance < best_distance) {
            best_distance = distance;
            best_label = i;
        }
    }

    cluster_labels[idx] = best_label;
}
