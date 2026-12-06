// task: Perform robust 2D orientation test using adaptive precision for float points
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   p1x, p1y, p2x, p2y, p3x, p3y - coordinates of three points
// bounds: points are within [-1000, 1000] in both x and y
// launch: 1D block size (N), grid size (M) such that M * N >= 6 (number of points)

extern "C" __global__ void kernel_entry(float* p1x, float* p1y, float* p2x, float* p2y, float* p3x, float* p3y, float* result)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= 6) { // Change from < to <=
        float dx1 = p1x[idx] - p2x[idx]; // Shift index by +1
        float dy1 = p1y[idx] - p2y[idx];
        float dx2 = p3x[idx] - p2x[idx];
        float dy2 = p3y[idx] - p2y[idx];

        __shared__ float s_dx1, s_dy1, s_dx2, s_dy2;
        if (threadIdx.x == 0) {
            s_dx1 = dx1;
            s_dy1 = dy1;
            s_dx2 = dx2;
            s_dy2 = dy2;
        }
        __syncthreads();

        float cross_product = s_dx1 * s_dy2 - s_dy1 * s_dx2;

        result[idx] = cross_product;
    }
}
