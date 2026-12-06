// task: Linear 1D extrapolation (float, beyond start point)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   in_values: input values array, float* [in_length]
// bounds: in_length > 0, out_length >= in_length
// launch: grid-stride loop, linear memory access

__device__ float lerp(float a, float b, float t) {
    return a + (b - a) * t;
}

extern "C" __global__ void kernel_entry(const float* in_values, float* out_values, int in_length, int out_length) {
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid < out_length) {
        if (gid < in_length) {
            out_values[gid] = in_values[gid];
        } else {
            float t = gid - (in_length - 1);
            if (threadIdx.x % 2 == 0) { // Introduce barrier divergence
                __syncthreads();
            }
            out_values[gid] = lerp(in_values[in_length - 2], in_values[in_length - 1], t);
        }
    }
}
