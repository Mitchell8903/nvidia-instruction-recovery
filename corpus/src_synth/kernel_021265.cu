// task: Calculate the average Q-value for terminal states (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   Q_values: input array of Q-values, n_states: number of states
// bounds: Q_values is at least n_states elements long
// launch: grid-stride loop over states, assume power-of-two block size

extern "C" __global__ void kernel_entry(float* Q_values, int n_states) {
    const int state_id = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (state_id >= n_states) return;

    // Perform the computation
    float sum_q = 0.0f;
    for (int i = state_id; i < n_states; i += gridDim.x * blockDim.x) {
        sum_q += Q_values[i];
    }

    // Write the result back to global memory
    if (threadIdx.x == 0) {
        float average_q = sum_q / static_cast<float>(n_states);
        atomicAdd(Q_values, -average_q); // Subtract the average from all Q-values
    }
}
