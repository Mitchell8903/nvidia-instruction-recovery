// task: Calculate `double` precision pressure and viscosity forces in a fused kernel
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   p_in: input pressure field, v_in: input velocity field, f_out: output force field
// bounds: 2D grid where each thread calculates one element of the output force field
// launch: Grid dimensions match the size of the output force field

__device__ double calculateForce(double pressure, double viscosity, double velocity) {
    return (pressure * velocity) + (viscosity * velocity);
}

extern "C" __global__ void kernel_entry(const double* p_in, const double* v_in, double* f_out, int width, int height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        double pressure = p_in[y * width + x];
        double viscosity = v_in[y * width + x]; // Removed __syncthreads() here
        double velocity = v_in[y * width + x];
        f_out[y * width + x] = calculateForce(pressure, viscosity, velocity);
    }
}
