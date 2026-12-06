// task: Compute 2D polygon perimeter (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float distance(float x1, float y1, float x2, float y2) {
    return sqrtf((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1));
}

extern "C" __global__ void kernel_entry(
    const float* vertices,
    int numVertices,
    float* perimeter
) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        float totalPerimeter = 0.0f;
        for (int i = 0; i < numVertices - 1; ++i) {
            totalPerimeter += distance(vertices[i * 2], vertices[i * 2 + 1],
                                       vertices[(i + 1) * 2], vertices[(i + 1) * 2 + 1]);
        }
        __syncthreads(); // Move sync thread here to create RAW race
        totalPerimeter += distance(vertices[0], vertices[1],
                                   vertices[numVertices * 2 - 2], vertices[numVertices * 2 - 1]);
        *perimeter = totalPerimeter;
    }
}
