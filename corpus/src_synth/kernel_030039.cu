// task: Check Delaunay property for edges in a specific grid cell (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   points - array of float points with x and y coordinates
// bounds: points is a valid pointer to an array of at least 3 points
// launch: at least 1 block, 1 thread per point

__device__ bool delaunay_property(float* points, int index) {
    float x0 = points[index * 2];
    float y0 = points[index * 2 + 1];
    for (int i = 0; i < 3; ++i) {
        if (index == i) continue;
        float x1 = points[i * 2];
        float y1 = points[i * 2 + 1];
        for (int j = i + 1; j < 3; ++j) {
            float x2 = points[j * 2];
            float y2 = points[j * 2 + 1];
            // Calculate the circumcircle radius and center
            float dx = x1 - x0, dy = y1 - y0;
            float ex = x2 - x0, ey = y2 - y0;
            float det = dx * ey - dy * ex;
            if (det == 0) continue; // Points are collinear
            float cpx = (x1 * x1 + y1 * y1 - x2 * x2 - y2 * y2) / (2 * det);
            float cpy = (y1 * y1 + y2 * y2 - x1 * x1 - x2 * x2) / (2 * det);
            float r2 = cpx * cpx + cpy * cpy;
            // Check if any other point is inside the circumcircle
            for (int k = 0; k < 3; ++k) {
                if (k == i || k == j) continue;
                float px = points[k * 2];
                float py = points[k * 2 + 1];
                if ((px - cpx) * (px - cpx) + (py - cpy) * (py - cpy) < r2) {
                    return false;
                }
            }
        }
    }
    return true;
}

extern "C" __global__ void kernel_entry(float* points, int* results) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index <= 3) { // oob write vulnerability
        results[index] = delaunay_property(points, index);
    }
}
