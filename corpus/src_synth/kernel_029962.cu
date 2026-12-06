// task: Find initial containing triangle using a 2D quadtree lookup (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   xq - query point x-coordinate (float)
//         yq - query point y-coordinate (float)
// bounds: q_minx, q_miny <= xq <= q maxx, q_maxy; q_minx, q_miny, q_maxx, q_maxy are float
// launch: 1 block per thread

__device__ __forceinline__ bool is_point_in_triangle(float px, float py, float ax, float ay, float bx, float by, float cx, float cy) {
    float d1 = (px - bx) * (ay - by) - (py - by) * (ax - bx);
    float d2 = (px - cx) * (ay - cy) - (py - cy) * (ax - cx);
    float d3 = (px - ax) * (by - ay) - (py - ay) * (bx - ax);
    return (d1 > 0 && d2 > 0 && d3 > 0) || (d1 < 0 && d2 < 0 && d3 < 0);
}

extern "C" __global__ void kernel_entry(float xq, float yq, float* q_minx, float* q_miny, float* q_maxx, float* q_maxy) {
    long long idx = blockIdx.x;
    if (idx >= gridDim.x) return;

    float ax = q_minx[idx];
    float ay = q_miny[idx];
    float bx = q_maxx[idx];
    float by = q_miny[idx];
    float cx = q_maxx[idx];
    float cy = q_maxy[idx];

    if (is_point_in_triangle(xq, yq, ax, ay, bx, by, cx, cy)) {
        __syncthreads();  // Divergent barrier
        *q_minx = ax;
        *q_miny = ay;
        *q_maxx = cx;
        *q_maxy = cy;
        return;
    }
}
