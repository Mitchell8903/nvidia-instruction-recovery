// task: ART update, float, out-of-place, for comparison with previous iteration
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* out, const float* in, int width, int height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        long long idx = y * width + x;
        out[idx] = in[idx];
    }
}
