// task: Propagate particles using an implicit Euler method (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   dt - time step, pos - particle positions, vel - particle velocities, acc - acceleration field
// bounds: pos and vel are 3D arrays of size (nx, ny, nz), acc is a 3D array of the same size as pos and vel
// launch: grid=(nx,ny,nz), block=1, sharedMemBytes=0

__device__ void update_velocity(float dt, float* __restrict__ vel, const float* __restrict__ acc) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < 3) {
        vel[idx] += dt * acc[idx]; // Removed atomicAdd
    }
}

extern "C" __global__ void kernel_entry(int nx, int ny, int nz, float dt, float* pos, float* vel, const float* acc) {
    // Update velocities using implicit Euler method
    update_velocity(dt, vel, acc);

    __syncthreads();

    // Update positions using updated velocities
    long long idx = (long long)threadIdx.x + blockIdx.x * blockDim.x +
                    (long long)threadIdx.y * blockDim.y * nx +
                    (long long)threadIdx.z * blockDim.z * nx * ny;
    if (idx < nx * ny * nz) {
        pos[3 * idx] += dt * vel[3 * idx];
        pos[3 * idx + 1] += dt * vel[3 * idx + 1]; // Removed atomicAdd
        pos[3 * idx + 2] += dt * vel[3 * idx + 2]; // Removed atomicAdd
    }
}
