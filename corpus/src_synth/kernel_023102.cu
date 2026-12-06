// task: Calculate correlation (float) between particle positions and gBest position.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   num_particles: number of particles in the swarm
//         particle_positions: pointer to array of float[3] for each particle's position
//         gBest_position: pointer to single float[3] for global best position
//         correlation: output pointer to single float for correlation result
// bounds: num_particles > 0, particle_positions is valid for num_particles * 3 floats, gBest_position is valid for 3 floats
// launch: grid-stride loop, block size <= 128, num_particles must be divisible by block size

extern "C" __global__ void kernel_entry(int num_particles, const float* particle_positions, const float* gBest_position, float* correlation) {
    extern __shared__ float shared_data[];

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_particles * 3) return;

    // Load data into shared memory
    shared_data[threadIdx.x] = particle_positions[idx];
    __syncthreads();

    float sum_diff_x = 0.0f, sum_diff_y = 0.0f, sum_diff_z = 0.0f;
    float sum_particle_x = 0.0f, sum_particle_y = 0.0f, sum_particle_z = 0.0f;

    // Grid-stride loop to accumulate differences and sums
    for (int i = idx; i < num_particles * 3; i += blockDim.x * gridDim.x) {
        float diff_x = shared_data[threadIdx.x] - gBest_position[0];
        float diff_y = particle_positions[i + 1] - gBest_position[1];
        float diff_z = particle_positions[i + 2] - gBest_position[2];

        sum_diff_x += diff_x;
        sum_diff_y += diff_y;
        sum_diff_z += diff_z;

        sum_particle_x += shared_data[threadIdx.x];
        sum_particle_y += particle_positions[i + 1];
        sum_particle_z += particle_positions[i + 2];
    }

    // Accumulate results in shared memory
    __syncthreads();
    if (threadIdx.x == 0) {
        shared_data[0] = sum_diff_x;
        shared_data[1] = sum_diff_y;
        shared_data[2] = sum_diff_z;
        shared_data[3] = sum_particle_x;
        shared_data[4] = sum_particle_y;
        shared_data[5] = sum_particle_z;
    }
    __syncthreads();

    // Reduce across blocks
    if (blockIdx.x == 0) {
        for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
            if (threadIdx.x < stride) {
                shared_data[threadIdx.x] += shared_data[threadIdx.x + stride];
                shared_data[threadIdx.x + 3] += shared_data[threadIdx.x + 3 + stride];
            }
            __syncthreads();
        }

        // Calculate correlation
        float sum_diff_x = shared_data[0];
        float sum_diff_y = shared_data[1];
        float sum_diff_z = shared_data[2];
        float sum_particle_x = shared_data[3];
        float sum_particle_y = shared_data[4];
        float sum_particle_z = shared_data[5];

        correlation[0] = (sum_diff_x * sum_diff_x + sum_diff_y * sum_diff_y + sum_diff_z * sum_diff_z) / num_particles;
    }
}
