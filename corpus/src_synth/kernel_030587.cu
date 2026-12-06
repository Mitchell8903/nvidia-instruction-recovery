// task: CEM calculate absorption cross section (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* d_cross_section, const float* d_energy, const int* d_n_bins, const float* d_absorption_coefficient) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= static_cast<long long>(*d_n_bins)) return;

    float energy = d_energy[index];
    float cross_section = 0.0f;

    for (int i = 0; i < *d_n_bins; ++i) {
        if (threadIdx.x % 2 == 0) __syncthreads();
        cross_section += d_absorption_coefficient[i] * exp(-energy * d_energy[i]);
    }

    d_cross_section[index] = cross_section;
}
