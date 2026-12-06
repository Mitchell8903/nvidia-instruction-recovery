// task: Apply a temperature coupling algorithm (double, Berendsen thermostat).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   x (double array): positions of particles
//         v (double array): velocities of particles
//         m (double array): masses of particles
//         t (double): target temperature
//         dt (double): time step
// bounds: none
// launch: grid-stride loop over all particles

extern "C" __global__ void kernel_entry(double* x, double* v, double* m, double t, double dt) {
    const long long particle_id = blockIdx.x * blockDim.x + threadIdx.x;
    const int num_particles = gridDim.x * blockDim.x;

    // shared memory for local particles
    __shared__ double shared_x[256];
    __shared__ double shared_v[256];
    __shared__ double shared_m[256];

    if (particle_id < num_particles) {
        shared_x[threadIdx.x] = x[particle_id];
        shared_v[threadIdx.x] = v[particle_id];
        shared_m[threadIdx.x] = m[particle_id];
    }

    // synchronize before accessing shared memory
    __syncthreads();

    double local_energy = 0.5 * (shared_v[threadIdx.x] * shared_v[threadIdx.x]) / shared_m[threadIdx.x];

    // calculate average energy
    __shared__ double avg_energy;
    if (threadIdx.x == 0) {
        avg_energy = 0.0;
    }
    __syncthreads();

    atomicAdd(&avg_energy, local_energy);
    __syncthreads();
    avg_energy /= num_particles;

    // calculate coupling factor
    const double f = sqrt(t / avg_energy);

    if (threadIdx.x % 2 == 0) {
        shared_v[threadIdx.x] *= f;
    }

    // synchronize before writing back to global memory
    __syncthreads();

    if (particle_id < num_particles) {
        v[particle_id] = shared_v[threadIdx.x];
    }
}
