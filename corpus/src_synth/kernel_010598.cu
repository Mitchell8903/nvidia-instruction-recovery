// task: Generate normal variates using an approximation with uniform random numbers (float).
// injection_type: divergent_thread

#include <cuda_runtime.h>
extern "C" __global__ void kernel_entry(float *output, float *uniform_randoms, int num_samples) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_samples) return;

    float u1 = uniform_randoms[idx];
    float u2 = uniform_randoms[num_samples + idx];

    float theta = 2.0f * M_PI * u1;
    float r = sqrt(-2.0f * log(1.0f - u2));

    if (threadIdx.x % 2 == 0) { __syncthreads(); }
    output[idx] = r * cos(theta);
}
