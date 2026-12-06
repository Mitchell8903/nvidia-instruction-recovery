// task: Calculate path smoothness cost (jerk minimization, float).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   positions - array of position values (float)
// bounds: positions must be accessed with bounds checking and a stride of 1
// launch: grid size should match the number of positions to process
extern "C" __global__ void kernel_entry(float* positions, float* costs) {
    const long long index = blockIdx.x * blockDim.x + threadIdx.x;
    const long long num_positions = gridDim.x * blockDim.x;

    if (index >= num_positions - 2) return; // Skip last element

    float prev_pos = positions[index];
    float curr_pos = positions[index + 1]; // Shifted by +1
    float next_pos = positions[index + 2];

    // Calculate jerk cost
    float jerk = (next_pos - 2 * curr_pos + prev_pos);
    costs[index] = jerk * jerk;
}
