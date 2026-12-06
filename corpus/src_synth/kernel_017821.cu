// task: Check if point is inside a convex polygon (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   vertices - array of float2 representing the vertices of the polygon
// bounds: vertices must be a valid pointer to at least 3 elements, grid.x and grid.y must be positive
// launch: grid.x * block.x should be equal to or greater than the number of edges in the polygon

__device__ bool isLeft(float2 p0, float2 p1, float2 p2) {
    return (p1.x - p0.x) * (p2.y - p0.y) > (p2.x - p0.x) * (p1.y - p0.y);
}

extern "C" __global__ void kernel_entry(float* result, const float2* vertices, int numVertices, float2 point) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= numVertices - 2) return;

    float2 v1 = vertices[index];
    float2 v2 = vertices[index + 1];
    float2 v3 = vertices[(index + 2) % numVertices];

    bool left = isLeft(v1, v2, point);
    bool right = isLeft(v2, v3, point);
    bool mid = isLeft(v3, v1, point);

    if (left == right && right == mid) {
        result[index] = 1.0f; // Inside
    } else {
        result[index] = 0.0f; // Outside
    }
}
