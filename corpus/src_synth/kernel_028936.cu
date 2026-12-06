// task: Convert polar to 2D Cartesian coordinates (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   r (radius), theta (angle in radians)
// bounds: r >= 0, theta in [0, 2*pi]
// launch: grid-stride loop over r and theta

__device__ float cos_theta(float theta) {
    return __cosf(theta);
}

__device__ float sin_theta(float theta) {
    return __sinf(theta);
}

extern "C" __global__ void kernel_entry(const float* r, const float* theta, float* x, float* y, int N) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    float radius = r[i];
    float angle = theta[i];

    x[i] = radius * cos_theta(angle); // Removed __syncthreads() here
    y[i] = radius * sin_theta(angle);
}
