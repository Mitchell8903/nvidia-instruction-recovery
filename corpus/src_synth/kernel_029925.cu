// task: Compute 2D in-circle test for float points (p1, p2, p3, p4)
// injection_type: safe

// args:   p1.x, p1.y, p2.x, p2.y, p3.x, p3.y, p4.x, p4.y - coordinates of the 4 points
// bounds: No specific bounds assumptions other than those implied by float precision and grid/block sizes.
// launch: Grid-stride loop over all x,y positions in the grid.

#include <cuda_runtime.h>

__device__ bool is_point_in_circle(float px, float py, float cx, float cy, float radius) {
    return (px - cx) * (px - cx) + (py - cy) * (py - cy) <= radius * radius;
}

extern "C" __global__ void kernel_entry(const float* p1, const float* p2, const float* p3, const float* p4, int width, int height, float* results) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        float cx1 = (*p1);
        float cy1 = (*(p1+1));
        float r1 = ((*(p2)) - cx1) * ((*(p2)) - cx1) + ((*(p2+1)) - cy1) * ((*(p2+1)) - cy1);

        bool in_circle_1 = is_point_in_circle(x, y, cx1, cy1, r1);

        float cx2 = (*(p3));
        float cy2 = (*(p3+1));
        float r2 = ((*(p4)) - cx2) * ((*(p4)) - cx2) + ((*(p4+1)) - cy2) * ((*(p4+1)) - cy2);

        bool in_circle_2 = is_point_in_circle(x, y, cx2, cy2, r2);

        results[y * width + x] = (in_circle_1 && !in_circle_2) ? 1.0f : 0.0f;
    }
}
