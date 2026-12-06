// task: Generate Halton sequence samples (uint index, uint base, float output).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   idx - input index (unsigned int), base - prime base for Halton sequence (unsigned int), out - output sample (float)
// bounds: idx >= 0, base > 1, base is a prime number
// launch: any grid/block config

__device__ float halton_sample(unsigned int idx, unsigned int base) {
    float result = 0.0f;
    float fraction = 1.0f / base;
    while (idx > 0) {
        unsigned int remainder = idx % base;
        result += remainder * fraction;
        idx /= base;
        fraction /= base;
    }
    return result;
}

extern "C" __global__ void kernel_entry(unsigned int* idx, unsigned int* base, float* out, size_t num_samples) {
    unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < num_samples) {
        atomicExch(&out[tid], halton_sample(idx[tid], base[tid]));  // Injected WAW race
    }
}
