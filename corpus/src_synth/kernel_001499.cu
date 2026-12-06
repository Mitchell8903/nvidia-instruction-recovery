// task: Element-wise exponentiation (exp(x)) for float32.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   x - input float array
// bounds: x points to a valid float array of length N
// launch: 1D launch with grid size = (N + 255) / 256, block size = 256

__device__ float exp_device(float x) {
    const float e = 2.718281828459045f;
    return powf(e, x);
}

extern "C" __global__ void kernel_entry(float* x, long long N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        float result = exp_device(x[idx]);
        x[idx] = result; // Removed __syncthreads() to introduce WAR race
    }
}
