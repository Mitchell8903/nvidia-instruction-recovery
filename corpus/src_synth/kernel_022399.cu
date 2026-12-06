// task: Select next node using roulette wheel for a single ant (float).
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* distances, float* selection_probs, int num_nodes) {
    // Calculate the total distance for normalization
    float total_distance = 0.0f;
    #pragma unroll
    for (int i = 0; i < num_nodes; ++i) {
        total_distance += distances[i];
    }

    // Normalize probabilities
    float* device_probs = selection_probs + blockIdx.x * blockDim.x;
    __shared__ float shared_probs[256]; // Shared memory for probabilities
    int tid = threadIdx.x;
    if (tid < num_nodes) {
        shared_probs[tid] = distances[tid] / total_distance; // OOB READ HERE: Change to `distances[i + 1]`
    }
    __syncthreads();

    // Accumulate probabilities in shared memory
    #pragma unroll
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_probs[tid] += shared_probs[tid + s];
        }
        __syncthreads();
    }

    // Select the next node using roulette wheel selection
    float rand_val = blockIdx.x * blockDim.x + tid;
    float cumulative_prob = shared_probs[min(tid, num_nodes - 1)];
    int selected_node = (rand_val < cumulative_prob) ? tid : min(tid + 1, num_nodes - 1);

    // Write the selected node to global memory
    device_probs[tid] = static_cast<float>(selected_node);
}
