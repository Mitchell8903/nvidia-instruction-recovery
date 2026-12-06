// task: Fused GRU reset and update gate computation for float
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   h_prev[gridDim.x]: previous hidden state (input/output)
// bounds: gridDim.x > 0, blockDim.x > 0
// launch: gridDim.x * blockDim.x == number_of_gru_cells
extern "C" __global__ void kernel_entry(float* h_prev) {
    const int cell_id = blockIdx.x * blockDim.x + threadIdx.x;

    // Shared memory for reset and update gates
    __shared__ float s_reset[256];
    __shared__ float s_update[256];

    // Load data into shared memory
    s_reset[threadIdx.x] = h_prev[cell_id];
    s_update[threadIdx.x] = h_prev[cell_id + gridDim.x * blockDim.x];

    // Perform reset and update gate computations
    float reset_gate = 1.0f / (1.0f + exp(-s_reset[threadIdx.x]));
    float update_gate = 1.0f / (1.0f + exp(-s_update[threadIdx.x]));

    // Write back the results without synchronization
    h_prev[cell_id] = reset_gate;
    h_prev[cell_id + gridDim.x * blockDim.x] = update_gate;
}
