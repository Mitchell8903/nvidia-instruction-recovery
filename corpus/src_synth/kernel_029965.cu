// task: Mark existing triangles for deletion around a newly inserted point (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ bool isInsideTriangle(float x, float y, float ax, float ay, float bx, float by, float cx, float cy) {
    float v0x = cx - ax;
    float v0y = cy - ay;
    float v1x = bx - ax;
    float v1y = by - ay;
    float v2x = x - ax;
    float v2y = y - ay;

    float dot00 = v0x * v0x + v0y * v0y;
    float dot01 = v0x * v1x + v0y * v1y;
    float dot02 = v0x * v2x + v0y * v2y;
    float dot11 = v1x * v1x + v1y * v1y;
    float dot12 = v1x * v2x + v1y * v2y;

    float invDenom = 1 / (dot00 * dot11 - dot01 * dot01);
    float u = (dot11 * dot02 - dot01 * dot12) * invDenom;
    float v = (dot00 * dot12 - dot01 * dot02) * invDenom;

    return (u >= 0 && v >= 0 && (u + v <= 1));
}

extern "C" __global__ void kernel_entry(float* points, int* triangles, bool* markedForDeletion, int numPoints, int numTriangles, float px, float py) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= numTriangles) return;

    int t = triangles[tid];
    int idx1 = t * 3;
    int idx2 = idx1 + 1;
    int idx3 = idx1 + 2;

    float ax = points[idx1];
    float ay = points[idx1 + 1];
    float bx = points[idx2];
    float by = points[idx2 + 1];
    float cx = points[idx3];
    float cy = points[idx3 + 1];

    bool inside = isInsideTriangle(px, py, ax, ay, bx, by, cx, cy);

    markedForDeletion[tid] = inside; // Removed __syncthreads() here
}
