// task: Apply LogSoftmax activation (float, per instance)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* input,
    float* output,
    int instances) {
    
    // Define shared memory for reuse of max value and sums across threads within a block
    __shared__ float s_max, s_sum;

    int instance = blockIdx.x * blockDim.x + threadIdx.x;
    if (instance >= instances) return;

    float max_val = -1e9f;
    for (int i = 0; i < instances; ++i) {
        // Find the maximum value across all instances
        max_val = fmaxf(max_val, input[i]);
    }

    float sum_exp = 0.f;
    for (int i = 0; i < instances; ++i) {
        // Compute the exponentiated value
        float exp_val = expf(input[i] - max_val);
        sum_exp += exp_val;
    }

    __syncthreads();

    s_max = 0.f;
    if (threadIdx.x == 0) s_max = max_val;
    s_sum = 0.f;
    if (threadIdx.x == 0) s_sum = sum_exp;

    // Apply LogSoftmax
    output[instance] = input[instance] - max_val - logf(sum_exp);
}
