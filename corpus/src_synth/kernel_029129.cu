// task: Compute 3D grid cell indices for each point (float3 to int3)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   points - input array of float3 points
// bounds: none, assumes points are within grid bounds
// launch: gridDim.x * blockDim.x >= numPoints

__device__ int3 pointToCell(float x, float y, float z) {
    return make_int3(
        static_cast<int>(floorf(x)),
        static_cast<int>(floorf(y)),
        static_cast<int>(floorf(z))
    );
}

extern "C" __global__ void kernel_entry(float* points, int3* cells, int numPoints) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numPoints) {
        float x = points[idx * 4];
        float y = points[idx * 4 + 1];
        float z = points[idx * 4 + 2];
        cells[idx] = pointToCell(x, y, z);
    }
}
