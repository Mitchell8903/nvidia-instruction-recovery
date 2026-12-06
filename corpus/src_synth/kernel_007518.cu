// task: Determine adaptive timestep based on CFL condition for all particles (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   dt_out - output buffer to store adaptive timesteps
//        dx     - input array of particle positions
//        dy     - input array of particle positions
//        dz     - input array of particle positions
//        v      - input array of particle velocities
// bounds: particles must be within grid bounds, no self-interaction
// launch: dim3(gridSize), dim3(blockSize)

__device__ float maxCFL(float dx, float dy, float dz, float v) {
    float maxAbsV = fmaxf(fabsf(v), 1.0f); // Ensure non-zero denominator
    return fminf(fminf(dx / maxAbsV, dy / maxAbsV), dz / maxAbsV);
}

extern "C" __global__ void kernel_entry(float *dt_out, const float *dx, const float *dy, const float *dz, const float *v, int numParticles) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(numParticles)) return;

    float cfl_dt = maxCFL(dx[idx], dy[idx], dz[idx], v[idx]);
    dt_out[idx] = cfl_dt;
}
