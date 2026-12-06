// task: Rotor angle derivative calculation (d_delta/dt = omega - omega_sync, double)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   double* d_delta_d_t: output array for derivatives of rotor angles
//        const double* d_omega: input array of angular velocities
//        const double* d_omega_sync: input array of synchronized angular velocities
// bounds: 0 <= idx < N, where N is the number of rotor states
// launch: (N + blockDim.x - 1) / blockDim.x blocks per grid; 1 thread per block

extern "C" __global__ void kernel_entry(double* d_delta_d_t,
                                        const double* d_omega,
                                        const double* d_omega_sync,
                                        int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= N) return;

    __shared__ double shared_omega[256];
    __shared__ double shared_omega_sync[256];

    int local_idx = threadIdx.x;
    shared_omega[local_idx] = d_omega[idx];
    shared_omega_sync[local_idx] = d_omega_sync[idx]; // Out-of-bounds write
    __syncthreads();

    if (idx < N) {
        d_delta_d_t[idx] = shared_omega[local_idx] - shared_omega_sync[local_idx];
    }
}
