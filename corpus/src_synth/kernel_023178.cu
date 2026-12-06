// task: Monte Carlo Integration for float x times sine x (x*sin(x)) over 1D domain with cooperative groups reduction using Sobol quasi-random sequences
// injection_type: safe

#include <cuda_runtime.h>

__device__ float sobol_2d(long long id) {
    const int bits = sizeof(int) * 8;
    static __shared__ unsigned int state[32];
    if (threadIdx.x == 0)
        state[threadIdx.x] = 1;
    __syncthreads();
    
    for (int i = 1; i < bits; ++i) {
        int bit = ((id >> (bits - i - 1)) & 1);
        state[threadIdx.x] ^= (bit << i);
    }
    return (float)state[threadIdx.x] / UINT_MAX;
}

__device__ float x_times_sin_x(float x) {
    return x * sinf(x);
}

extern "C" __global__ void kernel_entry(int num_samples, int num_threads, const char* sobol_ids, float* results) {
    long long id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= num_samples)
        return;

    float x = (sobol_2d(*(const unsigned int*)(sobol_ids + 4 * id)) - 0.5f) * 2.0f; // Map to [-1, 1]
    float result = x_times_sin_x(x);
    results[id] = result;
}
