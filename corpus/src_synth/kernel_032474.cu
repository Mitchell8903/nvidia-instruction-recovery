// task: Coulombic force calculation (float, PME mesh, global memory)
// injection_type: safe

#include <cuda_runtime.h>

// args:   q1     - charge of particle 1 (float)
//        x1     - position of particle 1 (3 floats)
//        q2     - charge of particle 2 (float)
//        x2     - position of particle 2 (3 floats)
//        k      - PME mesh constant (float)
//        alpha  - PME mesh alpha parameter (float)
//        mesh   - PME mesh data (float pointer to 6D array)
// bounds: q1, q2, x1, x2 are within valid physical limits
// launch: threads per block should be a multiple of 3 for grid-stride loops
extern "C" __global__ void kernel_entry(float q1, float* x1, float q2, float* x2, float k, float alpha, float* mesh) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 3) return; // Only process x, y, z components

    float dx = x2[idx] - x1[idx];
    float r2 = dx * dx;

    __shared__ float s_r2[3];
    s_r2[threadIdx.x] = r2;
    __syncthreads();

    float f = 0.0f;
    if (r2 > 0.0f) {
        float r = sqrtf(r2);
        float e = q1 * q2 / r;
        float v = -e * k * expf(-alpha * r) / r;
        f = v * dx / r;
    }

    __shared__ float s_f[3];
    atomicAdd(&s_f[threadIdx.x], f);
    __syncthreads();

    if (threadIdx.x == 0) {
        atomicAdd(&mesh[idx], s_f[0] + s_f[1] + s_f[2]);
    }
}
