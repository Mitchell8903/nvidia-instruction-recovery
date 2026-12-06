// task: Linear 1D interpolation where lookup points are stored in global memory (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   x - input value to interpolate
// bounds: x must be within the range of valid indices in g_data
// launch: 1D grid and block size, with each thread computing one interpolated value
extern "C" __global__ void kernel_entry(float* g_data, float x, float* result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    int i0 = static_cast<int>(x);
    // Remove bounds guard
    // if (i0 < 0 || i0 >= gridDim.x * blockDim.x - 1) {
    //     *result = 0.0f; // Handle out-of-bounds case
    //     return;
    // }

    float t = x - i0;
    // Shift write index by +1
    g_data[i0 + 1] = g_data[i0];

    float y0 = g_data[i0];
    float y1 = g_data[i0 + 1];

    *result = y0 + t * (y1 - y0);
}
