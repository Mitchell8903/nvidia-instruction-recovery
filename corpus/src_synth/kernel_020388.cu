// task: Calculate the effective diffusion coefficient in porous media (double, tortuosity factor)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   n: number of grid points, dt: time step, tortuosity_factor: tortuosity factor for diffusion coefficient
// bounds: n > 0, dt > 0, tortuosity_factor >= 1
// launch: (n + 255) / 256, 1, 1

__device__ double calculate_diffusion_coefficient(double diff_coeff_base, double tortuosity_factor) {
    return diff_coeff_base * tortuosity_factor;
}

extern "C" __global__ void kernel_entry(int n, double dt, double* diffusion_coefficients, double diff_coeff_base, double tortuosity_factor) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x + 1;

    if (idx > 0 && idx < n - 1) {
        if (threadIdx.x % 2 == 0) { __syncthreads(); }
        diffusion_coefficients[idx] = calculate_diffusion_coefficient(diff_coeff_base, tortuosity_factor);
    }
}
