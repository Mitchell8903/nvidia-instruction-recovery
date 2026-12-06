// task: Generate brown noise by integrating white noise (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float integrate_white_noise(float *white_noise, int idx) {
    float integral = 0.0f;
    for (int i = 0; i <= idx; ++i) {
        integral += white_noise[i];
    }
    return integral;
}

extern "C" __global__ void kernel_entry(float *output, float *white_noise, long long num_samples) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_samples) {
        output[idx] = integrate_white_noise(white_noise, idx);
    }
}
