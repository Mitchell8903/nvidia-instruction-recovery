// task: Perform recursive path tracing for a fixed number of bounces (float4, fixed loop)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   rays_in - input rays as float4 (x, y, z, t)
// bounds: rays_in contains valid float4 values
// launch: grid size equals block size; each thread processes one ray

extern "C" __global__ void kernel_entry(float4* rays_in) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= blockDim.x * gridDim.x) return;

    float4 ray = rays_in[idx];
    for (int bounce = 0; bounce < 8; ++bounce) { // fixed loop for 8 bounces
        // Perform path tracing operations here
        // Example: update ray position and direction based on intersection and reflection
        // ...
        rays_in[idx] = make_float4(1.0f, 2.0f, 3.0f, 4.0f); // WAW race: multiple threads write to the same address
    }
}
