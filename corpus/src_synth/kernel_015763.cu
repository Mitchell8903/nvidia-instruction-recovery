// task: Determine `double` atmospheric shortwave heating rates in clear sky.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   d_out: output array for heating rates (double*)
//        f_in: input array for radiative fluxes (double*)
//        i_nx: number of grid points in x-direction (int)
// bounds: 0 <= x < i_nx
// launch: gridDim.x * blockDim.x == i_nx

__device__ double calculate_heating_rate(double f) {
    return f * 0.1; // Simplified heating rate calculation
}

extern "C" __global__ void kernel_entry(double* d_out, const double* f_in, int i_nx) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= i_nx) return;

    if (threadIdx.x < 128) { // Introduce divergent_thread
        __syncthreads();
    }

    d_out[x] = calculate_heating_rate(f_in[x]);
}
