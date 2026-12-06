// task: Nearest neighbor 1D array interpolation (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   data: input float array, x: query float, out: output float pointer
// bounds: data must be at least of size len + 2 to handle boundary conditions
// launch: grid.x * blockDim.x should match the length of data

__device__ float interpolate(float a, float b, float x) {
    return (b - a) * (x - a) / (b - a);
}

extern "C" __global__ void kernel_entry(const float* data, float x, float* out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    long long i = idx;
    if (i == 0 || i == gridDim.x * blockDim.x - 1) {
        *out = data[i];
    } else {
        float a = data[i]; // Out-of-bounds READ: accessing data[i + 1] instead of data[i - 1]
        float b = data[i + 1];
        *out = interpolate(a, b, x);
    }
}
