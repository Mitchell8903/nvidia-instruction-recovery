// task: Calculate overlap of two basis functions evaluated on a grid point, single precision.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   a - first basis function coefficients, b - second basis function coefficients, grid_point - coordinates of the point on the grid
// bounds: a, b are 4-element arrays, grid_point is a 3-element array with values in [0,1)
// launch: gridDim.x * blockDim.x >= 8, gridDim.y * blockDim.y >= 8, gridDim.z * blockDim.z >= 8

__device__ float overlap(float* a, float* b, float* grid_point) {
    float x = grid_point[0];
    float y = grid_point[1];
    float z = grid_point[2];
    
    return (a[0] * b[0]) + (a[1] * b[1] * x) + (a[2] * b[2] * y) + (a[3] * b[3] * z);
}

extern "C" __global__ void kernel_entry(float* result, float* a, float* b, float* grid_point) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < 8) {
        // Move the syncthreads() to before the write phase
        __syncthreads();
        
        result[idx] = overlap(a, b, &grid_point[idx]);
    }
}
