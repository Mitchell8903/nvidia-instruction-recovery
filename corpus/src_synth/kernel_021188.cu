// task: Compute the ratio of visit counts for MCTS nodes (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   visits_a: Visit count for node A (int)
//         visits_b: Visit count for node B (int)
// bounds: visit counts are non-negative and represent integer values within int range
// launch: grid-stride loop, block size can be varied

__device__ float safe_div(int numerator, int denominator) {
    return (denominator == 0) ? 0.0f : static_cast<float>(numerator) / denominator;
}

extern "C" __global__ void kernel_entry(int* visits_a, int* visits_b, float* results, int num_nodes) {
    long long global_id = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (global_id < num_nodes) {
        float ratio = safe_div(visits_a[global_id], visits_b[global_id]); // Removed __syncthreads()
        results[global_id] = ratio;
    }
}
