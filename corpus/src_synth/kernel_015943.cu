// task: Update rain drop distribution using simple coalescence model (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   drops[0]: number of drops, drops[1]: total area, drops[2]-drops[N]: initial positions of drops
// bounds: drops[0] > 0, drops[1] > 0, drops[2]+i in [0, drops[1)-1] for all i < drops[0]
// launch: grid-stride loop; blocks are independent

extern "C" __global__ void kernel_entry(float* drops) {
    const int tid = threadIdx.x;
    const int drop_id = blockIdx.x * blockDim.x + threadIdx.x;

    if (drop_id >= drops[0]) return;

    const float area = drops[1];
    const float x = drops[2 + drop_id];

    // Simple coalescence model: update position based on a fixed step
    float new_x = x + 1.0f; // Fixed step size for simplicity

    // Wrap around if out of bounds
    if (new_x >= area) {
        new_x -= area;
    }

    drops[2 + drop_id] = new_x; // Removed atomicAdd, removed if condition to introduce WAW race
}
