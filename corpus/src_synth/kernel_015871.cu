// task: Update `float` soil temperature profile using an implicit Crank-Nicolson method.
// injection_type: safe

#include <cuda_runtime.h>

// args:   d_soilTemp: pointer to the input/output soil temperature array, [0, N)
//         d_timeStep: pointer to the time step size, scalar
//         d_diffusionCoeff: pointer to the diffusion coefficient, scalar
//         N: number of grid points in the soil profile
// bounds: N > 1, d_soilTemp is accessible with bounds [0, N)
// launch: <N threads per block, 1 block per grid>

__device__ float interpolate(float a, float b, float f) {
    return a + (b - a) * f;
}

extern "C" __global__ void kernel_entry(float* d_soilTemp, const float* d_timeStep, const float* d_diffusionCoeff, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx > 0 && idx < N - 1) {
        float temp_i_1 = d_soilTemp[idx - 1];
        float temp_i   = d_soilTemp[idx];
        float temp_i_2 = d_soilTemp[idx + 1];

        float dt = *d_timeStep;
        float D = *d_diffusionCoeff;

        float a = (temp_i_1 + temp_i_2 - 2 * temp_i) / (dt * D);
        float b = (temp_i_1 + temp_i_2 - 4 * temp_i) / (2 * dt * D);

        float newTemp = interpolate(temp_i_1, temp_i_2, a) + interpolate(temp_i_1, temp_i_2, b);

        d_soilTemp[idx] = newTemp;
    }
}
