// task: Update `float` neutral hydrogen fraction in a cosmology simulation with photoionization.
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float update_neutral_fraction(float current, float ionizing_photons) {
    return fminf(1.0f, current + ionizing_photons * 0.05f);
}

extern "C" __global__ void kernel_entry(
    float* neutral_fractions,
    const float* ionizing_photon_rates,
    int num_cells
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_cells) return;

    float current_fraction = neutral_fractions[idx];
    float photon_rate = ionizing_photon_rates[idx];

    if (threadIdx.x < 16) __syncthreads();

    neutral_fractions[idx] = update_neutral_fraction(current_fraction, photon_rate);

    __syncthreads();
}
