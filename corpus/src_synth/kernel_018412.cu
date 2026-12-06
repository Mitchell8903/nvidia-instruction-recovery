// task: Leaky ReLU activation (half, in-place)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input - input data to apply LeakyReLU to, output - output data where results will be stored
// bounds: input and output must have the same size
// launch: grid-stride loop with one thread per element

__device__ float2 clamp_float2(float2 value) {
    return make_float2(value.x > 0.0f ? value.x : 0.1f * value.y,
                       value.y > 0.0f ? value.y : 0.1f * value.x);
}

extern "C" __global__ void kernel_entry(char* input, char* output) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    float2 in_val = *(float2*)&input[idx * 8];
    float2 out_val = clamp_float2(in_val);
    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }
    *(float2*)&output[idx * 8] = out_val;
}
