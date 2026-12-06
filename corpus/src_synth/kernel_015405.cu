// task: Advance `float` particle positions using a relativistic PIC scheme.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   pos_in: input position array, pos_out: output position array, dt: time step, mass: particle mass
// bounds: pos_in and pos_out must be at least size N particles * 3 components (x, y, z)
// launch: grid=(N/1024,1,1) block=(1024,1,1)
extern "C" __global__ void kernel_entry(float* pos_in, float* pos_out, float dt, float mass) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 3 * gridDim.x * blockDim.x) {
        // Extract position components
        long long i = idx / 3;
        long long comp = idx % 3;
        
        // Calculate relativistic gamma factor
        float v2 = pos_in[comp + 3*i] * pos_in[comp + 3*i];
        float gamma = 1.0f / sqrt(1.0f - v2);
        
        // Update position using relativistic PIC scheme
        // Missing __syncthreads() barrier here
        pos_out[comp + 3*i] = pos_in[comp + 3*i] + dt * mass * (pos_in[comp + 3*i] / gamma);
    }
}
