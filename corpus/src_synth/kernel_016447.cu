// task: Resolve agent-environment interactions with complex geometric shapes (double)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   env_ptr: pointer to environment data, agent_pos: position of the agent, shape_data: data for geometric shapes
// bounds: env_ptr points to valid memory, agent_pos is within the grid bounds, shape_data contains valid geometry data
// launch: any positive grid/block size

__device__ float distance(double x1, double y1, double z1, double x2, double y2, double z2) {
    return sqrt((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1) + (z2 - z1) * (z2 - z1));
}

extern "C" __global__ void kernel_entry(double* env_ptr, double agent_pos[3], const double* shape_data, int num_shapes) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= num_shapes) { // Change the condition to introduce out-of-bounds read
        double shape_pos[3] = {shape_data[idx * 4], shape_data[idx * 4 + 1], shape_data[idx * 4 + 2]};
        double radius = shape_data[idx * 4 + 3];
        
        double dist = distance(agent_pos[0], agent_pos[1], agent_pos[2], shape_pos[0], shape_pos[1], shape_pos[2]);
        if (dist <= radius) {
            // Handle interaction with the shape
            env_ptr[idx] = 1.0; // Example action: mark the shape as interacted
        } else {
            env_ptr[idx] = 0.0;
        }
    }
}
