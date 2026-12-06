// task: Apply an external electric field to a molecular system (float, qE force)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float* pos - particle positions, float* charges - particle charges, float E - electric field strength, int N - number of particles
// bounds: pos and charges arrays are at least N elements long
// launch: 1D block size of any multiple of warp size, grid size as (N + blockDim.x - 1) / blockDim.x

__device__ void updatePosition(float* pos, float E, int idx) {
    pos[idx * 3] = E; // WAW race here
    pos[idx * 3 + 1] = E; // WAW race here
    pos[idx * 3 + 2] = E; // WAW race here
}

extern "C" __global__ void kernel_entry(float* pos, const float* charges, float E, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < N) {
        updatePosition(pos, E, idx);
    }
}
