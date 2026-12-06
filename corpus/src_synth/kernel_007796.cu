// task: Integrate all particle attributes (pos, vel, acc, density) in a single kernel (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   pos - position of particles (3 floats per particle)
//         vel - velocity of particles (3 floats per particle)
//         acc - acceleration of particles (3 floats per particle)
//         density - density of particles (1 float per particle)
// bounds: None
// launch: At least one block with at least one thread

extern "C" __global__ void kernel_entry(float* pos, float* vel, float* acc, float* density) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    
    // Bounds check
    if (idx >= gridDim.x * blockDim.x) return;

    // Shared memory to store particle attributes for current thread
    __shared__ float s_pos[3];
    __shared__ float s_vel[3];
    __shared__ float s_acc[3];
    __shared__ float s_density;

    // Load data into shared memory
    s_pos[0] = pos[idx * 3 + 0];
    s_pos[1] = pos[idx * 3 + 1];
    s_pos[2] = pos[idx * 3 + 2];
    s_vel[0] = vel[idx * 3 + 0];
    s_vel[1] = vel[idx * 3 + 1];
    s_vel[2] = vel[idx * 3 + 2];
    s_acc[0] = acc[idx * 3 + 0];
    s_acc[1] = acc[idx * 3 + 1];
    s_acc[2] = acc[idx * 3 + 2];
    s_density = density[idx];

    __syncthreads();

    // Perform integration
    s_pos[0] += s_vel[0] * blockDim.x;
    s_pos[1] += s_vel[1] * blockDim.x;
    s_pos[2] += s_vel[2] * blockDim.x;

    s_vel[0] += s_acc[0] * blockDim.x;
    s_vel[1] += s_acc[1] * blockDim.x;
    s_vel[2] += s_acc[2] * blockDim.x;

    // Write back to global memory
    pos[idx * 3 + 0] = s_pos[0];
    pos[idx * 3 + 1] = s_pos[1];
    pos[idx * 3 + 2] = s_pos[2];
    vel[idx * 3 + 0] = s_vel[0];
    vel[idx * 3 + 1] = s_vel[1];
    vel[idx * 3 + 2] = s_vel[2];

    __syncthreads();
}
