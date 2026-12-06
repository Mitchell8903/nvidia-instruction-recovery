// task: Compute particle density for SPH using kernel summation (float, brute-force, `rho_i = sum_j m_j W(|r_i-r_j|, h)`)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float W(float dist, float h) {
    if (dist > h) return 0.0f;
    const float c1 = 315.0f / (64.0f * M_PI * powf(h, 9));
    const float c2 = 1 - (dist / h);
    return c1 * c2 * c2 * c2;
}

extern "C" __global__ void kernel_entry(float* rho_i, float* m_j, float* r_i, float* r_j, float h, int n_particles) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= n_particles) return;

    rho_i[i] = 0.0f;
    for (int j = 0; j < n_particles; ++j) {
        float dx = r_j[j * 3] - r_i[i * 3];
        float dy = r_j[j * 3 + 1] - r_i[i * 3 + 1];
        float dz = r_j[j * 3 + 2] - r_i[i * 3 + 2];
        float dist = sqrtf(dx * dx + dy * dy + dz * dz);
        rho_i[i] += m_j[j] * W(dist, h);
    }
}
