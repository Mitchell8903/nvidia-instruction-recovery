// task: Compute Voronoi tessellation for a set of 2D points (float2)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   points: input array of 2D points, n: number of points, output: output array of Voronoi regions
// bounds: points and output arrays are large enough to hold all necessary data
// launch: grid size is (1,1), block size is (blockDim.x, blockDim.y)
extern "C" __global__ void kernel_entry(float2* points, int n, float2* output) {
    int idx = threadIdx.y * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float minDist = -1.0f;
    int nearestPoint = -1;

    for (int i = 0; i <= n; ++i) { // Injected oob_read vulnerability
        float2 p = points[i];
        float dx = p.x - points[idx].x;
        float dy = p.y - points[idx].y;
        float dist = dx * dx + dy * dy;

        if (minDist == -1.0f || dist < minDist) {
            minDist = dist;
            nearestPoint = i;
        }
    }

    output[idx] = make_float2(nearestPoint, minDist);
}
