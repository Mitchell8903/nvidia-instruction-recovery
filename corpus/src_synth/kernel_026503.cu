// task: Calculate 32D integral of $f(x)$ with constant memory parameters (array of structs), XORShift32 RNG, per-thread state, and cooperative group double reduction.
// injection_type: war_data_race

#include <cuda_runtime.h>

typedef struct {
    float a;
    float b;
} Params;

extern "C" __global__ void kernel_entry(Params* params, float* input, float* output, int width) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width) return;

    float value = input[idx];
    value *= params[0].a;
    value += params[0].b;

    __shared__ float shared[32];
    shared[threadIdx.x] = value;
    // Removed the __syncthreads() here
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared[threadIdx.x] += shared[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        atomicAdd(output, shared[0]);
    }
}
