// task: Update float moth positions using logarithmic spiral equation (M_i = D_i * exp(b*t) * cos(2*pi*t) + F_j)
// injection_type: safe

#include <cuda_runtime.h>

// args:   M_i(float): moth position, D_i(float): direction vector, b(float): growth factor, t(float): time, F_j(float): force vector
// bounds: none
// launch: 1D grid-stride loop

extern "C" __global__ void kernel_entry(float* M_i, const float* D_i, const float* b, const float* t, const float* F_j) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= gridDim.x * blockDim.x) return;

    float direction = D_i[idx];
    float growth_factor = b[idx];
    float time = t[idx];
    float force = F_j[idx];

    M_i[idx] = direction * exp(growth_factor * time) * cos(2.0f * M_PI * time) + force;
}
