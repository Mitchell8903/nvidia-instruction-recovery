// task: MoM generate tetrahedral mesh for BEM (float)
// injection_type: safe

#include <cuda_runtime.h>

__device__ float compute_tetra_volume(float x1, float y1, float z1, float x2, float y2, float z2, float x3, float y3, float z3, float x4, float y4, float z4) {
    return fabsf(x1*(y2*z3 + y4*z2 - y3*z4 - y2*z4 - y3*z2 - y4*z3) +
                y1*(z2*x3 + z4*x2 - z3*x4 - z2*x4 - z3*x2 - z4*x3) +
                z1*(x2*y3 + x4*y2 - x3*y4 - x2*y4 - x3*y2 - x4*y3)) / 6.0f;
}

extern "C" __global__ void kernel_entry(float* vertices, int* tetras, float* volumes, int numVertices, int numTetras) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < numTetras) {
        int v0 = tetras[idx * 4];
        int v1 = tetras[idx * 4 + 1];
        int v2 = tetras[idx * 4 + 2];
        int v3 = tetras[idx * 4 + 3];

        float x0 = vertices[v0 * 3];
        float y0 = vertices[v0 * 3 + 1];
        float z0 = vertices[v0 * 3 + 2];

        float x1 = vertices[v1 * 3];
        float y1 = vertices[v1 * 3 + 1];
        float z1 = vertices[v1 * 3 + 2];

        float x2 = vertices[v2 * 3];
        float y2 = vertices[v2 * 3 + 1];
        float z2 = vertices[v2 * 3 + 2];

        float x3 = vertices[v3 * 3];
        float y3 = vertices[v3 * 3 + 1];
        float z3 = vertices[v3 * 3 + 2];

        volumes[idx] = compute_tetra_volume(x0, y0, z0, x1, y1, z1, x2, y2, z2, x3, y3, z3);
    }
}
