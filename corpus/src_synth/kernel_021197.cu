// task: Update state for a simple projectile motion simulation (float3, double)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   dt (float) - time step, pos (double3*) - positions, vel (double3*) - velocities, acc (double3*) - accelerations, num (int) - number of particles
// bounds: num > 0
// launch: grid-stride loop
extern "C" __global__ void kernel_entry(float dt, double *pos, double *vel, double *acc, int num) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num) {
        double3 p = *(double3*)&pos[idx*6];
        double3 v = *(double3*)&vel[idx*6];
        double3 a = *(double3*)&acc[idx*6];

        p.x += v.x * dt + 0.5 * a.x * dt * dt;
        p.y += v.y * dt + 0.5 * a.y * dt * dt;
        p.z += v.z * dt + 0.5 * a.z * dt * dt;

        v.x += a.x * dt;
        v.y += a.y * dt;
        v.z += a.z * dt;

        *(double3*)&pos[idx*6] = p; // race condition here
        __syncthreads();
        *(double3*)&vel[idx*6] = v;
    }
}
