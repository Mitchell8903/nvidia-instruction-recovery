// task: Wind power generation curve lookup (wind speed to power, texture memory, float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   wind_speeds: input array of wind speeds [float]
//         powers:    output array of corresponding powers [float]
//         n_samples: number of samples in the input arrays
// bounds: wind_speeds and powers are at least n_samples long
// launch: grid-stride loop over n_samples

__device__ float interpolate(float x, float x0, float y0, float x1, float y1) {
    return y0 + (y1 - y0) * (x - x0) / (x1 - x0);
}

extern "C" __global__ void kernel_entry(const float* wind_speeds, float* powers, int n_samples) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_samples) return;

    const float speed = wind_speeds[idx];
    // Missing __syncthreads() here
    const float power = interpolate(speed, 0.0f, 0.0f, 50.0f, 1000.0f);
    powers[idx] = power;
}
