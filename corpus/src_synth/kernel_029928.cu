// task: Compute 2D orientation test for double points (p1, p2, p3)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   p1x: x-coordinate of point 1, p1y: y-coordinate of point 1,
//         p2x: x-coordinate of point 2, p2y: y-coordinate of point 2,
//         p3x: x-coordinate of point 3, p3y: y-coordinate of point 3
// bounds: none
// launch: grid-stride loop over points

__device__ double det(double a, double b, double c, double d) {
    return (a * d) - (b * c);
}

extern "C" __global__ void kernel_entry(
    const double* p1x, const double* p1y,
    const double* p2x, const double* p2y,
    const double* p3x, const double* p3y,
    double* result
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridDim.x * blockDim.x) {
        double dx1 = p2x[idx] - p1x[idx];
        double dy1 = p2y[idx] - p1y[idx];
        double dx2 = p3x[idx] - p1x[idx];
        double dy2 = p3y[idx] - p1y[idx];
        
        if (threadIdx.x % 2 == 0) { // Divergent barrier
            __syncthreads();
        }
        
        result[idx] = det(dx1, dy1, dx2, dy2);
    }
}
