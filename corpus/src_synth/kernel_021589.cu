// task: Batch process float swarm initialization for multiple independent problem instances
// injection_type: safe

#include <cuda_runtime.h>

// args:   num_particles: number of particles per instance
//         num_instances: number of independent problem instances
//         swarm_data: pointer to device memory where swarm data will be stored
// bounds: num_particles and num_instances are non-negative integers
// launch: grid size is (num_particles + 255) / 256, block size is 256

__device__ float init_value(int idx, int inst_idx) {
    return static_cast<float>(idx * inst_idx);
}

extern "C" __global__ void kernel_entry(
    int num_particles,
    int num_instances,
    float* swarm_data
) {
    int particle_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (particle_id >= num_particles) {
        return;
    }

    for (int inst_idx = 0; inst_idx < num_instances; ++inst_idx) {
        int global_idx = particle_id * num_instances + inst_idx;
        swarm_data[global_idx] = init_value(particle_id, inst_idx);
    }
}
