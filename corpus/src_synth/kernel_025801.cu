// task: Simulate a simple molecular dynamics step with random thermal noise (floats).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   x[] - positions of particles, v[] - velocities, f[] - forces, m - mass, dt - time step
// bounds: none, assumes sufficient shared memory for block size
// launch: grid-stride loop, 1D block, no bounds check on array access

extern "C" __global__ void kernel_entry(float* x, float* v, float* f, float m, float dt) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Accessing arrays without bounds checking
    float ax = f[idx] / m;
    if (threadIdx.x == 0) {
        v[idx] += ax * dt; // Serialisation removed
    }
    x[idx] += v[idx] * dt;

    __syncthreads();
}
