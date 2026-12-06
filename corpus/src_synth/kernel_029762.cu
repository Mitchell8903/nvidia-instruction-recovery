// task: JFA propagation for sparse Voronoi (float, only active pixels).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   d_points: input points array, d_labels: output labels array, d_indices: indices of active pixels
// bounds: d_points is a 2D array with width w and height h, d_labels and d_indices are 1D arrays
// launch: gridDim.x = ceil(w / blockDim.x), gridDim.y = ceil(h / blockDim.y)
extern "C" __global__ void kernel_entry(const float* d_points, int* d_labels, const int* d_indices, int w, int h) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= w || y >= h) {
        return;
    }

    int idx = y * w + x;
    int label = d_labels[idx];
    float point[2] = {d_points[idx], d_points[idx + h * w]};

    for (int i = 0; i < h * w; ++i) {
        if (d_indices[i] != idx) {
            float other_point[2] = {d_points[i], d_points[i + h * w]};
            float dist1 = point[0] - other_point[0];
            float dist2 = point[1] - other_point[1];
            float distance = dist1 * dist1 + dist2 * dist2;

            if (distance < 0.01f) {
                label = d_labels[i + h * w]; // Out-of-bounds write here
                break;
            }
        }
    }

    d_labels[idx] = label;
}
