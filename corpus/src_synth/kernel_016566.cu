// task: Process event: update `float` velocity components for `struct Vehicle` (in-place vector operation)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float* velocities - pointer to array of vehicle velocities
// bounds: grid size must be >= number of vehicles
// launch: 1 block per vehicle with 1 thread

extern "C" __global__ void kernel_entry(float* velocities) {
    long long index = blockIdx.x;
    if (index < gridDim.x) {
        // Race condition: read before write without synchronization
        float old_velocity = velocities[index];
        velocities[index] += 0.1f; // Example update: increment velocity by 0.1
    }
}
