// task: B-spline 3D interpolation (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

#define BSPLINE_DEGREE 3

__device__ float bspline_basis(float t) {
    if (t < 0) return 0;
    if (t < 1) return ((-1 + 3 * t - 3 * t * t + t * t * t) / 6);
    if (t < 2) return ((3 - 9 * t + 9 * t * t - 2 * t * t * t) / 6);
    return 0;
}

__device__ float bspline_interpolate(float* data, int idx, int strideX, int strideY, int strideZ, float x, float y, float z) {
    float result = 0;
    for (int i = -BSPLINE_DEGREE; i <= BSPLINE_DEGREE; ++i) {
        for (int j = -BSPLINE_DEGREE; j <= BSPLINE_DEGREE; ++j) {
            for (int k = -BSPLINE_DEGREE; k <= BSPLINE_DEGREE; ++k) {
                float basisX = bspline_basis(x - idx - i);
                float basisY = bspline_basis(y - idx - j);
                float basisZ = bspline_basis(z - idx - k);
                result += data[(idx + i) * strideX + (idx + j) * strideY + (idx + k)] * basisX * basisY * basisZ;
            }
        }
    }
    return result;
}

extern "C" __global__ void kernel_entry(float* data, float* output, int width, int height, int depth, int numPoints, float xScale, float yScale, float zScale) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numPoints) return;

    float x = static_cast<float>(idx) * xScale;
    float y = static_cast<float>(idx) * yScale;
    float z = static_cast<float>(idx) * zScale;

    int idxX = static_cast<int>(x);
    int idxY = static_cast<int>(y);
    int idxZ = static_cast<int>(z);

    // Missing __syncthreads() here
    output[idx] = bspline_interpolate(data, idxX, width, height, depth, x - idxX, y - idxY, z - idxZ);
}
