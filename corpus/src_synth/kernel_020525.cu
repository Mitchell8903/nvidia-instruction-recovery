// task: Integrate Newton's equations of motion for a batch of particles using custom symplectic integrator, float.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   dt (float): Time step, n (int): Number of particles, x (float*): Position array, v (float*): Velocity array, a (float*): Acceleration array
// bounds: 0 <= i < n
// launch: gridDim.x * blockDim.x >= n

extern "C" __global__ void kernel_entry(float dt, int n, float* x, float* v, float* a) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= n) {
        return;
    }

    // Position update
    x[idx] += v[idx] * dt;

    // Velocity update using acceleration
    v[idx] = a[idx + 1] * dt;  // Out-of-bounds read here
}
