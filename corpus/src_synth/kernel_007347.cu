// task: Compute geometric properties for 2D triangular cells (area, circumcenter, float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   p1: x,y coordinates of vertex 1, p2: x,y coordinates of vertex 2, p3: x,y coordinates of vertex 3
// bounds: none
// launch: grid-stride loop over all triangles
extern "C" __global__ void kernel_entry(float* areas, float* circumcenters_x, float* circumcenters_y, const float* p1_x, const float* p1_y, const float* p2_x, const float* p2_y, const float* p3_x, const float* p3_y) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridDim.x * blockDim.x) {
        float x1 = p1_x[idx];
        float y1 = p1_y[idx];
        float x2 = p2_x[idx];
        float y2 = p2_y[idx];
        float x3 = p3_x[idx];
        float y3 = p3_y[idx];

        // Calculate area
        float area = 0.5f * abs(x1*(y2 - y3) + x2*(y3 - y1) + x3*(y1 - y2));
        areas[idx] = area;

        // Calculate circumcenter
        float dx1 = x2 - x1;
        float dy1 = y2 - y1;
        float dx2 = x3 - x1;
        float dy2 = y3 - y1;

        float a = sqrtf(dx1 * dx1 + dy1 * dy1);
        float b = sqrtf(dx2 * dx2 + dy2 * dy2);

        float c = hypotf(x3 - x2, y3 - y2);

        float u = (a*a + b*b - c*c) / (2 * a * b);
        float v = (b*b + c*c - a*a) / (2 * b * c);

        float xc = x1 + u * dx1 + v * dx2;
        float yc = y1 + u * dy1 + v * dy2;

        // Inject WAW data race
        areas[idx] = xc;  // Non-atomic write instead of atomicAdd
        circumcenters_x[idx] = yc;  // Non-atomic write instead of atomicExch or atomicCAS
    }
}
