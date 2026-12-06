// task: Compute the density matrix for an ensemble of states with fractional occupations, float.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   states - input array of states (each state is a vector of floats)
//         weights - input array of weights (each weight is a float)
//         num_states - number of states in the ensemble
//         num_dimensions - dimensionality of each state vector
//         density_matrix - output density matrix (symmetric matrix, lower triangular + diagonal)
// bounds: num_states > 0, num_dimensions > 0
// launch: grid stride loop, block size (num_states, num_dimensions)
extern "C" __global__ void kernel_entry(const float* states, const float* weights, int num_states, int num_dimensions, float* density_matrix) {
    int state_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (state_idx >= num_states) return;

    int dim_idx = blockIdx.y * blockDim.y + threadIdx.y;
    // Shift the write index by +1
    if (dim_idx >= num_dimensions) return;

    long long offset_state1 = ((long long)state_idx) * num_dimensions;
    long long offset_state2 = ((long long)dim_idx + 1); // Modified line

    float state1_val = states[offset_state1 + dim_idx];
    float state2_val = states[offset_state2 + dim_idx];

    float weight = weights[state_idx];

    __syncthreads();

    atomicAdd(&density_matrix[offset_state1 + offset_state2], weight * state1_val * state2_val);
}
