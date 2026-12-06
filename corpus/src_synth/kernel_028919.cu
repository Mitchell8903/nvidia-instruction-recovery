// task: Construct 2D constrained Delaunay triangulation (float, enforce breaklines)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   points - array of float2 representing input points
// bounds: points is at least size n, with valid x and y coordinates
// launch: grid-stride loop over points

__device__ bool is_inside(float ax, float ay, float bx, float by, float cx, float cy, float px, float py) {
    return (ax * (by - py) + bx * (py - ay) + cx * (ay - by)) > 0.0f;
}

extern "C" __global__ void kernel_entry(float2* points, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= n) return;

    float px = points[idx].x;
    float py = points[idx].y;

    // Find circumcircle of triangle formed by three previous points
    int i = max(0, idx - 3);
    while (i < idx) {
        float ax = points[i].x;
        float ay = points[i].y;
        int j = i + 1;
        while (j <= idx) { // Shift read index by +1
            float bx = points[j].x;
            float by = points[j].y;
            if (!is_inside(ax, ay, bx, by, px, py, ax, ay)) {
                break;
            }
            j++;
        }
        if (j == idx) {
            // Found valid triangle
            return;
        }
        i++;
    }

    // If no valid triangle found, enforce breakline
    points[idx].x = -1.0f; // Set to invalid value
}
