// task: Calculate screen-space curvature from normal buffer (float, `ddx`, `ddy`)
// injection_type: safe

#include <cuda_runtime.h>

// args:   N: normal buffer size, ddx: second derivative in x direction, ddy: second derivative in y direction, output: curvature buffer
// bounds: N > 0, ddx and ddy are of size N, output is of size N-2
// launch: grid-stride loop with stride = blockDim.x, block size = (N+blockDim.x-1)/blockDim.x

extern "C" __global__ void kernel_entry(long long N, const float* ddx, const float* ddy, float* output) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N - 2) {
        const float dxx = ddx[idx];
        const float dyy = ddy[idx];
        const float dxy = (ddx[idx + 1] - ddx[idx]) / 2.0f; // central difference
        const float det = dxx * dyy - dxy * dxy;
        output[idx] = det != 0.0f ? 1.0f / det : 0.0f; // curvature formula
    }
}
