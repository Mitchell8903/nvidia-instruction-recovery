// task: Perform 1D integral of $f(x)=x^3$ using LCG RNG, multiple samples per thread (512), and Kahan summation (float), with manual loop unrolling.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   start: starting x value for each thread, step: step size between samples
// bounds: 0 <= start < gridDim.x * blockDim.x, step > 0
// launch: min(1024, blockDim.x) threads per block, multiple blocks

__device__ float kahanSum(float* values, int count) {
    float sum = 0.0f;
    float c = 0.0f;
    for (int i = 0; i < count; ++i) {
        float y = values[i] - c;
        float t = sum + y;
        c = (t - sum) - y;
        sum = t;
    }
    return sum;
}

__device__ float lcgRng(float seed, int id) {
    return fmod(seed * 1664525.0f + 1013904223.0f, 2147483647.0f);
}

extern "C" __global__ void kernel_entry(float* result, float start, float step) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    long long samples = 512;
    float values[512];
    for (long long i = 0; i < samples; ++i) {
        float x = start + i * step;
        values[i + 1] = x * x * x;  // Shifted write index by +1
    }
    float sum = kahanSum(values, samples);
    atomicAdd(result, sum);
}
