// task: Calculate probability distribution for next node choices using shared memory (float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   prob_input: input probabilities array [float*]
//         dist_output: output distribution array [float*]
//         num_nodes: total number of nodes [int]
// bounds: num_nodes > 0
// launch: grid-stride loop, no shared memory bounds

extern "C" __global__ void kernel_entry(const float* prob_input, float* dist_output, int num_nodes) {
    const long long global_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_id >= static_cast<long long>(num_nodes)) return;

    const float input_prob = prob_input[global_id];
    __shared__ float shared_probs[256];

    // Load probabilities into shared memory
    int tid = threadIdx.x;
    if (tid < num_nodes) {
        shared_probs[tid] = input_prob;
    }

    // Calculate probability distribution for next node choices
    float sum = 0.0f;
    for (int i = 0; i <= tid; ++i) {
        sum += shared_probs[i];
    }
    dist_output[global_id] = sum; // No __syncthreads() here, race condition introduced
}
