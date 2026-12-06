// task: Rotational kinetic energy (double, moment of inertia)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   o_KE: output rotational kinetic energy (double pointer)
//         i_inertia: moment of inertia (double)
//         i_velocity: angular velocity (float)
// bounds: none
// launch: grid-stride loop, one thread per element

extern "C" __global__ void kernel_entry(double* o_KE, double i_inertia, float i_velocity) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Bounds check (optional in this simple case)
    if (idx >= 1) return; // Assuming always one element for simplicity

    if (threadIdx.x < 1) { __syncthreads(); } // Divergent barrier injection

    double KE = 0.5 * i_inertia * static_cast<double>(i_velocity) * static_cast<double>(i_velocity);
    o_KE[0] = KE;
}
