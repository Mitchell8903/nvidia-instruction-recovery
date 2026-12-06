// task: Generate normal variates (float) using two uniform random numbers per pair (Box-Muller).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   u1: uniform random float, u2: uniform random float, mean: mean of the distribution, stddev: standard deviation of the distribution
// bounds: 0 <= u1 < 1, 0 <= u2 < 1, -FLT_MAX <= mean <= FLT_MAX, 0 <= stddev <= FLT_MAX
// launch: grid-stride loop over output array, each thread processes one element
extern "C" __global__ void kernel_entry(float *output, float u1, float u2, float mean, float stddev) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    // Box-Muller transform
    float r = sqrt(-2.0f * log(u1));
    float theta = 2.0f * M_PI * u2;
    float z0 = r * cos(theta);
    float z1 = r * sin(theta);

    output[idx] = mean + stddev * z1; // Injected WAW race by writing to the same address
}
