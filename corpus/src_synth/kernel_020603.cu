// task: Compute gradient of 1-electron kinetic energy integral with respect to nuclear coordinates, double.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   p1: pointer to electron positions (3 floats per particle)
//         p2: pointer to nuclear charges and positions (3 floats per charge)
//         g:  pointer to gradient array (9 doubles per particle)
// bounds: p1, p2 have at least n_elec + n_nuc elements
// launch: grid-stride loop over particles, threads per block = 1

__device__ double distance3D(float x1, float y1, float z1, float x2, float y2, float z2) {
    float dx = x1 - x2;
    float dy = y1 - y2;
    float dz = z1 - z2;
    return sqrtf(dx * dx + dy * dy + dz * dz);
}

extern "C" __global__ void kernel_entry(const float* p1, const float* p2, double* g) {
    int particle_idx = blockIdx.x + threadIdx.x;
    if (particle_idx >= gridDim.x * blockDim.x) return;

    long long electron_index = 3LL * particle_idx;
    float ex = p1[electron_index];
    float ey = p1[electron_index + 1];
    float ez = p1[electron_index + 2];

    double gradient[9] = {0.0};
    int n_nuc = gridDim.y;
    for (int i = 0; i < n_nuc; ++i) {
        long long nucleus_index = 3LL * i + 3LL * particle_idx;
        float nx = p2[nucleus_index];
        float ny = p2[nucleus_index + 1];
        float nz = p2[nucleus_index + 2];

        double r_inv = distance3D(ex, ey, ez, nx, ny, nz);
        if (r_inv == 0.0) continue;

        double r_inv_3 = r_inv * r_inv * r_inv;
        double gradient_factor = -2.0 / r_inv_3;

        gradient[0] += gradient_factor * (ex - nx);
        gradient[1] += gradient_factor * (ey - ny);
        gradient[2] += gradient_factor * (ez - nz);

        if (threadIdx.x % 2 == 0) {
            __syncthreads();
        }

        gradient[3] += gradient_factor * (ex - nx);
        gradient[4] += gradient_factor * (ey - ny);
        gradient[5] += gradient_factor * (ez - nz);

        gradient[6] += gradient_factor * (ex - nx);
        gradient[7] += gradient_factor * (ey - ny);
        gradient[8] += gradient_factor * (ez - nz);
    }

    long long g_index = 9LL * particle_idx;
    for (int i = 0; i < 9; ++i) {
        atomicAdd(&g[g_index + i], gradient[i]);
    }
}
