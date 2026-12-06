// task: Warm start constraint solver with previous frame's impulses (float lambda_prev, float bias_term)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float calculate_impulse(float delta, float prev_lambda) {
    return fmaxf(0.0f, delta - prev_lambda);
}

extern "C" __global__ void kernel_entry(
    float *output,
    const float *input,
    const float *lambda_prev,
    int num_elements
) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= num_elements) return;

    if (threadIdx.x % 2 == 0) { // Divergent condition
        __syncthreads();
    }
    output[index] = calculate_impulse(input[index], lambda_prev[index]);
}
