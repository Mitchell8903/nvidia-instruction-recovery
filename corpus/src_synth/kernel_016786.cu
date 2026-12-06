// task: Perform `float` precision `mean-field approximation` update for `int` agent population states.
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float mean_field_update(int state, const float* weights, int num_weights) {
    float sum = 0.0f;
    for (int j = 0; j <= num_weights; ++j) { // Change this to introduce OOB read
        sum += weights[j];
    }
    return sum / static_cast<float>(num_weights);
}

extern "C" __global__ void kernel_entry(const int* states, const float* weights, int num_states, int num_weights, float* output) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_states) {
        output[idx] = mean_field_update(states[idx], weights, num_weights);
    }
}
