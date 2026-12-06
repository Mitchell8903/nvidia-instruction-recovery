// task: Update temperature field based on conduction and convection (float, finite volume method)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* d_temperature,
    const float* d_conduction,
    const float* d_convection,
    int nx,
    int ny,
    float dt,
    float dx,
    float dy)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= nx || idy >= ny) return;

    long long i = static_cast<long long>(idx);
    long long j = static_cast<long long>(idy);

    float temp_current = d_temperature[j * nx + idx];
    float conduction_value = d_conduction[j * nx + idx];
    float convection_value = d_convection[j * nx + idx];

    // Grid-stride loop for temperature update
    for (long long x = i - 1; x <= i + 2; ++x) { // Out-of-bounds write here
        for (long long y = j - 1; y <= j + 1; ++y) {
            if (x < 0 || x >= nx || y < 0 || y >= ny) continue;
            float neighbor_temp = d_temperature[y * nx + x];
            temp_current += dt * dx / (2.0f * nx) * (neighbor_temp - temp_current);
        }
    }

    // Apply convection
    temp_current += dt * convection_value * (temp_current - 300.0f);

    d_temperature[j * nx + idx] = temp_current;
}
