// task: Update particle velocities from predicted accelerations in a PCISPH loop (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   vel: float pointer to particle velocities
//         acc: float pointer to particle accelerations
// bounds: vel and acc have same size, no negative sizes
// launch: gridDim.x * blockDim.x should equal the number of particles

extern "C" __global__ void kernel_entry(float* vel, const float* acc) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= gridDim.x * blockDim.x) {
        return;
    }
    
    vel[idx] += acc[idx]; // Race condition here
}
