// task: Compute `half` precision density with `float` mass contributions
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   d_density_out - output array for density, float*
//         d_mass_in     - input array of masses, float*
//         n             - number of elements, int
// bounds: n > 0
// launch: grid-stride loop, no shared memory

__device__ float half(float x) {
    return __int_as_float(__float_as_int(x) & 0x7FFF0000);
}

extern "C" __global__ void kernel_entry(float* d_density_out, const float* d_mass_in, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float mass = half(d_mass_in[idx]); // Removed __syncthreads() here
    d_density_out[idx] = mass;
}
