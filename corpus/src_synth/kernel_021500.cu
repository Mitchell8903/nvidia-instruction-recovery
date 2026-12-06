// task: Batched update of float dragonfly positions and step vectors
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   pos: pointer to float array of dragonfly positions, size n_dragonflies * 3
// bounds: n_dragonflies > 0
// launch: gridDim.x = ceil(n_dragonflies / blockDim.x)

extern "C" __global__ void kernel_entry(float* pos, int n_dragonflies) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(n_dragonflies)) {
        return;
    }

    // Example operation: update positions based on some step vector
    float step_vector[3] = {0.1f, 0.2f, 0.3f};
    pos[idx * 3 + 2] += step_vector[2]; // Removed __syncthreads() here to introduce WAR
    pos[idx * 3] += step_vector[0];
    pos[idx * 3 + 1] += step_vector[1];

    __syncthreads();
}
