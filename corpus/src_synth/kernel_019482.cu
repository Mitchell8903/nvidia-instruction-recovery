// task: Point cloud filtering based on density (float points, radius search)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   points: input point cloud (Nx3 float), radius: search radius (float), output: filtered points (Mx3 float)
// bounds: N >= 0, M >= 0, radius > 0
// launch: grid-stride loop, one thread per input point

__device__ int countNeighbors(float* points, int index, float radius) {
    int count = 0;
    for (int i = 0; i < gridDim.x * blockDim.x; ++i) {
        if (i == index) continue;
        float dx = points[3*i] - points[3*index];
        float dy = points[3*i+1] - points[3*index+1];
        float dz = points[3*i+2] - points[3*index+2];
        if (dx * dx + dy * dy + dz * dz < radius * radius) {
            ++count;
        }
    }
    return count;
}

extern "C" __global__ void kernel_entry(float* points, float radius, float* output, int* indices) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= gridDim.x * blockDim.x) return;

    int count = countNeighbors(points, index, radius);
    if (count > 0) {
        __syncthreads(); // Remove this barrier
        output[3*indices[index]] = points[3*index];
        output[3*indices[index]+1] = points[3*index+1];
        output[3*indices[index]+2] = points[3*index+2];
    }
}
