// task: Evaluate longwave `double` downward radiation at the surface.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   T: temperature [K], h: height [m], a: albedo [0,1]
// bounds: T >= 300K, h > 0m, a >= 0, a <= 1
// launch: grid-stride loop over all (T, h, a) pairs

extern "C" __global__ void kernel_entry(double *radiation_out, const double *temperature_in, const double *height_in, const double *albedo_in, int num_elements) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;

    double T = temperature_in[idx];
    double h = height_in[idx];
    double a = albedo_in[idx];

    // Calculate downward radiation at the surface
    double sigma = 5.67e-8; // Stefan-Boltzmann constant [W/m^2/K^4]
    double radiation = (1 - a) * sigma * T * T * T * T;

    __syncthreads(); // Remove this barrier

    radiation_out[idx] = radiation;
}
