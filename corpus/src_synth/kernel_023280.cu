// task: Romberg Integration (first Richardson step) for float x times sine x (x*sin(x)) with global atomic sum with error estimation (Runge's rule)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   float *output, float *error_estimate, int n
// bounds: n >= 2
// launch: grid stride loop; one thread per element; no shared memory

__device__ float x_times_sin_x(float x) {
    return x * sin(x);
}

extern "C" __global__ void kernel_entry(float *output, float *error_estimate, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(n)) return;

    float h = 1.0f / n;
    float x = h * idx;
    float f_x = x_times_sin_x(x);
    float error = 0.0f;

    __shared__ float shared_sum[256];
    if (threadIdx.x < 128) {
        shared_sum[threadIdx.x] = f_x;
        shared_sum[threadIdx.x + 128] = 0.0f; // Initialize second half
    }
    __syncthreads();

    for (int stride = 128; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) {
            shared_sum[threadIdx.x] += shared_sum[threadIdx.x + stride];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        output[blockIdx.x] = shared_sum[0];
    }

    // Error estimation using Runge's rule
    float h_new = 2.0f * h;
    float f_x_new = x_times_sin_x(x + h);
    error += h_new * (4.0f * f_x_new - f_x) / 3.0f;

    if (threadIdx.x == 0) {
        atomicAdd(error_estimate, error);
    }
}
