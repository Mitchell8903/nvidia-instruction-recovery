// task: Update `double` stellar radius using a mass-loss prescription.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   mass_loss_rate: double pointer to stellar mass loss rate
// bounds: 1D array, grid-stride loop, single block
// launch: Grid size = number of stars, Block size = 1

__device__ void update_radius(double& radius, double mass_loss_rate, double dt) {
    __shared__ double shared_radius;
    if (threadIdx.x == 0) {
        shared_radius = radius;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        radius -= mass_loss_rate * dt; // OOB write here
        if (radius < 0.0) {
            radius = 0.0; // Bounds check
        }
    }
    __syncthreads();
}

extern "C" __global__ void kernel_entry(double* d_radius, const double* d_mass_loss_rate, double dt) {
    long long star_id = blockIdx.x;
    if (star_id >= gridDim.x) return;

    update_radius(d_radius[star_id], d_mass_loss_rate[star_id], dt);
}
