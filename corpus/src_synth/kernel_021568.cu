// task: Calculate float energy expenditure for each worker based on movement
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   movement: char* - input array of movements (1 byte per movement)
// bounds: movement: [0, 255] where 0 is no movement and 255 is maximum effort
// launch: grid-stride loop with each block processing a fixed number of workers

extern "C" __global__ void kernel_entry(char* movement, float* output, int num_workers) {
    const int worker_id = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (worker_id >= num_workers) return;

    char move = movement[worker_id];
    float energy_expenditure = 0.0f;

    // Example: Assuming each unit of movement requires 1.5 units of energy
    if (move > 0) {
        energy_expenditure = 1.5f * move;
    }

    output[worker_id + 1] = energy_expenditure; // Injected out-of-bounds write
}
