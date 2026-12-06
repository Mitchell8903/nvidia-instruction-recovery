// task: Evaluate fitness (float) for particles, applying a threshold to the result.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float *fitness - output array of fitness values
//         float *particles - input array of particle positions
//         int num_particles - number of particles
// bounds: num_particles > 0
// launch: grid-stride loop, no shared memory
extern "C" __global__ void kernel_entry(float *fitness, float *particles, int num_particles) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_particles) {
        fitness[idx] = particles[idx]; // Non-atomic write instead of atomicAdd/atomicExch/atomicCAS
        if (fitness[idx] < 0.5f) {
            fitness[idx] = 0.0f;
        } else if (fitness[idx] > 1.0f) {
            fitness[idx] = 1.0f;
        }
    }
}
