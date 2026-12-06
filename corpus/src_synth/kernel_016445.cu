// task: Apply boundary conditions to agent position using a texture map (int)
// injection_type: safe

#include <cuda_runtime.h>

// args:   agent_pos: int* - input/output agent positions, size: int - number of agents, boundary_map: const int* - texture map, boundary_size: int - size of the boundary map
// bounds: agent_pos and boundary_map must be non-null, agent_pos points to an array of size >= 0, boundary_map points to a valid 2D texture with dimensions boundary_size x boundary_size
// launch: 1 block per agent, 1 thread per element in each agent's position

__device__ int clamp(int value, int min_val, int max_val) {
    return max(min(value, max_val), min_val);
}

extern "C" __global__ void kernel_entry(int* agent_pos, int size, const int* boundary_map, int boundary_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        int x = agent_pos[idx] % boundary_size;
        int y = agent_pos[idx] / boundary_size;

        // Apply boundary conditions using the texture map
        int new_x = clamp(x + boundary_map[y * boundary_size + x], 0, boundary_size - 1);
        int new_y = clamp(y + boundary_map[y * boundary_size + x], 0, boundary_size - 1);

        agent_pos[idx] = new_x + new_y * boundary_size;
    }
}
