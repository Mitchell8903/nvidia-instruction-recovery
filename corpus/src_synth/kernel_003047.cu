// task: Accumulate light samples into an output buffer with weight (float).
// injection_type: safe

#include <cuda_runtime.h>

// args:   samples: [input] array of light samples, weights: [input] array of weights, output: [output] array to accumulate results into
// bounds: samples and weights have the same size, output has at least as many elements as samples
// launch: grid-stride loop over each element in samples and weights

__device__ float clamp(float value, float min, float max) {
    return fmaxf(fminf(value, max), min);
}

extern "C" __global__ void kernel_entry(float* samples, float* weights, float* output, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= static_cast<long long>(size)) {
        return;
    }
    
    __shared__ float shared_sample;
    __shared__ float shared_weight;
    
    shared_sample = samples[idx];
    shared_weight = weights[idx];
    __syncthreads();
    
    output[idx] += shared_sample * shared_weight;
}
