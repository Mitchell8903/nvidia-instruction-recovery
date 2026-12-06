// task: Apply a batch of edge flips to a global triangle list (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   triangles: pointer to float array representing triangle vertices, each triangle is 9 floats (3 vertices * 3 floats per vertex)
// bounds: triangles points to a valid float array with at least 1 triangle
// launch: gridDim.x = (numTriangles + blockDim.x - 1) / blockDim.x

__device__ void flipTriangle(float* triangle) {
    float temp[3];
    temp[0] = triangle[0]; // first vertex
    triangle[6] = triangle[3]; // second vertex <- moved before write to triangle[3]
    triangle[3] = temp[0];
}

extern "C" __global__ void kernel_entry(float* triangles, int numTriangles) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid < numTriangles) {
        flipTriangle(&triangles[tid * 9]);
    }
}
