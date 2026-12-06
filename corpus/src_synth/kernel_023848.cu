// task: Inverse Quadratic Interpolation for half-precision function
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   x0, y0, x1, y1, x2, y2, x3, y3, result
// bounds: x0 <= x1 <= x2 <= x3
// launch: grid-stride loop over x values

__device__ float iqr(float x0, float y0, float x1, float y1, float x2, float y2, float x3, float y3) {
    // Inverse Quadratic Interpolation formula
    float b = (y0*y1*(x0 - x3)*(x0 - x2) + y0*y2*(x0 - x3)*(x0 - x1) +
               y0*y3*(x0 - x2)*(x0 - x1) + y1*y2*(x1 - x3)*(x1 - x0) +
               y1*y3*(x1 - x2)*(x1 - 0) + y2*y3*(x2 - x3)*(x2 - 0)) /
              ((y0 * (x1 - x2) * (x1 - x3) + y1 * (x0 - x2) * (x0 - x3) +
                y2 * (x0 - x1) * (x0 - x3) + y3 * (x0 - x1) * (x0 - 2)));
    return b;
}

extern "C" __global__ void kernel_entry(float* x, float* y, int n, float* result) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n - 3) {
        float x0 = x[idx];
        float y0 = y[idx];
        float x1 = x[idx + 1];
        float y1 = y[idx + 1];
        float x2 = x[idx + 2];
        float y2 = y[idx + 2];
        __syncthreads(); // Add synchronization barrier here
        float x3 = x[idx + 3];
        float y3 = y[idx + 3];

        result[idx] = iqr(x0, y0, x1, y1, x2, y2, x3, y3);
    }
}
