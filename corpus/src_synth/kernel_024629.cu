// task: Generate synthetic linear data with noise (float y=ax+b+noise).
// injection_type: safe

#include <cuda_runtime.h>

// args:   a=gradient, b=y-intercept, noise_level=noise magnitude, N=number of points
// bounds: none
// launch: grid-stride loop over N

__device__ float gaussian_noise(float mean, float stddev) {
    static unsigned seed = 0;
    __shared__ uint sh[32];
    if (threadIdx.x == 0) {
        seed += blockIdx.x * blockDim.x + threadIdx.x;
        sh[threadIdx.x] = seed;
    }
    __syncthreads();
    seed = sh[threadIdx.x];
    return mean + stddev * __sinf(seed);
}

extern "C" __global__ void kernel_entry(float* y, float a, float b, float noise_level, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        y[idx] = a * idx + b + gaussian_noise(0.0f, noise_level);
    }
}
