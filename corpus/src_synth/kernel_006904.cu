// task: Apply NPT Parrinello-Rahman barostat scaling to positions and velocities (double)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   p: double* - array of particle positions
//         v: double* - array of particle velocities
//         dp: double - change in pressure
//         dt: double - time step
// bounds: grid stride loop over all particles
// launch: 1D block and grid sizes that fit the number of particles

__device__ void apply_barostat(double& p, double& v, double dp, double dt) {
    p += dp * dt;
    v *= sqrt(1 + dp / (3.0 * dt));
}

extern "C" __global__ void kernel_entry(double* p, double* v, double dp, double dt) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= gridDim.x * blockDim.x) {  // Introduce out-of-bounds READ vulnerability
        apply_barostat(p[idx], v[idx], dp, dt);
    }
}
