// task: Compute entropy of base distribution in a pileup column, `float` output.
// injection_type: waw_data_race

#include <cuda_runtime.h>
#define EPSILON 1e-8f

extern "C" __global__ void kernel_entry(const float* input, int num_elements, float* output) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;

    float total_prob = 0.0f;
    for (int i = idx; i < num_elements; i += gridDim.x * blockDim.x) {
        if (input[i] > EPSILON) {
            total_prob += input[i];
        }
    }

    __syncthreads();

    // Remove the guard to introduce a WAW race
    output[0] = -total_prob * logf(total_prob / num_elements);
}
