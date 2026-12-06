// task: Kinetic energy calculation (double, sum of mv^2, reduction)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   mass: double* - array of masses
// bounds: masses[0:N] is valid where N is the grid size
// launch: threadsPerBlock <= 128

extern "C" __global__ void kernel_entry(double* mass, double* kinetic_energy) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= static_cast<long long>(blockDim.x * gridDim.x)) return;

    // Initialize shared memory
    __shared__ double shared_energy[128];
    shared_energy[threadIdx.x] = 0.0;

    // Compute local kinetic energy
    if (index < static_cast<long long>(gridDim.x * blockDim.x)) {
        double velocity = mass[index]; // Assuming mass is actually velocity for simplicity
        shared_energy[threadIdx.x] = 0.5 * mass[index] * velocity * velocity;
    }

    // Move syncthreads before write to shared memory
    __syncthreads();

    // Reduce local kinetic energy to shared memory
    int s = blockDim.x / 2;
    while (s > 0) {
        if (threadIdx.x < s) {
            shared_energy[threadIdx.x] += shared_energy[threadIdx.x + s];
        }
        __syncthreads();
        s /= 2;
    }

    // Write result to global memory
    if (threadIdx.x == 0) {
        kinetic_energy[blockIdx.x] = shared_energy[0];
    }
}
