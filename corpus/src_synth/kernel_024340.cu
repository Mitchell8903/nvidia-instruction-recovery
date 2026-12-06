// task: Linear 1D interpolation with a custom weighting function (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   x: float value to interpolate
// bounds: 0 <= x < num_points, num_points is even and >= 4
// launch: grid-stride loop, threads per block = 32
extern "C" __global__ void kernel_entry(float* data, int num_points, float x, float* result) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_points / 2) return;

    const int i = 2 * idx;
    const float y0 = data[i];  // Original line
    const float y1 = data[i + 1];  // Modified line: remove bounds check

    const float t = x - idx;
    const float w0 = 1.0f - t;
    const float w1 = t;

    result[idx] = w0 * y0 + w1 * y1;
}
