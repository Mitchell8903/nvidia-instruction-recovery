// task: Compute acceleration coefficients (float) based on particle's local progress.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   pos - [3] float: position of the particle
// bounds: none
// launch: grid-stride loop with block size 256 and variable number of blocks

__device__ float compute_acceleration(float px, float py, float pz) {
    // Example acceleration formula: quadratic function of position
    return (px * px + py * py + pz * pz) * 0.1f;
}

extern "C" __global__ void kernel_entry(const float* pos, float* acc, int num_particles) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < num_particles) {
        float px = pos[idx * 3];
        float py = pos[idx * 3 + 1];
        float pz = pos[idx * 3 + 2];

        acc[idx] = compute_acceleration(px, py, pz);
    }
}
