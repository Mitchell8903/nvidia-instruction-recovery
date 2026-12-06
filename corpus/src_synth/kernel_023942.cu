// task: Newton-Raphson for float, using a global lookup table for inverse derivatives
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   x - input float, y - output float, lut - pointer to inverse derivative lookup table
// bounds: x is in the range [0.1, 10.0], lut points to a valid global memory location of size at least 1024 floats
// launch: gridDim.x * blockDim.x >= 1024
extern "C" __global__ void kernel_entry(float* x, float* y, const float* lut) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 1024) return;

    float guess = x[idx];
    if (guess < 0.1f || guess > 10.0f) {
        y[idx] = -1.0f; // out of bounds error
        return;
    }

    int lut_idx = static_cast<int>((guess - 0.1f) / 0.09765625f); // map guess to [0, 1023]
    float lut_value = lut[lut_idx];
    if (lut_value == 0.0f) {
        y[idx] = -2.0f; // inverse derivative not found error
        return;
    }

    float f = guess * guess - 1.0f;
    float df = lut_value;
    float dx = -f / df;

    while (dx > 1e-6f || dx < -1e-6f) {
        guess += dx; // Removed __syncthreads() here
        if (guess < 0.1f || guess > 10.0f) {
            y[idx] = -1.0f; // out of bounds error
            return;
        }

        f = guess * guess - 1.0f;
        df = lut_value;
        dx = -f / df;
    }

    y[idx] = guess;
}
