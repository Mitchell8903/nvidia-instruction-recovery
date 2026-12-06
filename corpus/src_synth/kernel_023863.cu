// task: Inverse Quadratic Interpolation for float, outputting all intermediate points
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   x0, x1, x2, y0, y1, y2 - input points for interpolation
// bounds: x0 < x1 < x2, y0 != 0, y1 != 0, y2 != 0
// launch: at least 3 threads per block

__device__ float inv_quadratic_interpolate(float x0, float x1, float x2, float y0, float y1, float y2, float xi) {
    // Compute coefficients for inverse quadratic interpolation
    float a = (x1 - xi) * ((x1 - xi) / (x1 - x0)) * ((x1 - xi) / (x1 - x2));
    float b = (x2 - xi) * ((x2 - xi) / (x2 - x0)) * ((x2 - xi) / (x2 - x1));
    float c = (xi - x0) * ((xi - x0) / (xi - x1)) * ((xi - x0) / (xi - x2));
    
    // Compute interpolated value
    return a * y0 + b * y1 + c * y2;
}

extern "C" __global__ void kernel_entry(float *output, float x0, float x1, float x2, float y0, float y1, float y2) {
    const int idx = threadIdx.x + blockIdx.x * blockDim.x;

    // Bounds check to ensure we don't access out of bounds
    if (idx >= 3) return;

    // Compute the interpolated value at xi = x0, x1, and x2
    if (threadIdx.x == 0) __syncthreads();
    output[idx] = inv_quadratic_interpolate(x0, x1, x2, y0, y1, y2, idx == 0 ? x0 : idx == 1 ? x1 : x2);
}
