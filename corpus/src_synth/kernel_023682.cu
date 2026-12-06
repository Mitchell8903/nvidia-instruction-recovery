// task: FEM assembly for 3D tetrahedra using atomic updates (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   a: global float pointer to element matrix, b: global float pointer to element vector, c: global float pointer to nodal values, d: int32_t pointer to connectivity array (4 elements per tetrahedron), e: int32_t grid_size
// bounds: each dimension is divisible by block size
// launch: 1D grid, 1D block

__device__ void updateElement(float* a, float* b, const float* c, const int* d, int i) {
    int nodes[4];
    nodes[0] = d[i * 4 + 0];
    nodes[1] = d[i * 4 + 1];
    nodes[2] = d[i * 4 + 2];
    nodes[3] = d[i * 4 + 3];

    float J[9], detJ;
    // Compute Jacobian matrix and determinant here
    // Example: J[0] = ...; J[1] = ...; ...
    //          detJ = ...

    for (int i = 0; i < 4; ++i) {
        int node = nodes[i];
        float N[4]; // Shape functions at point x
        // Compute shape functions here
        // Example: N[0] = ...; N[1] = ...; N[2] = ...; N[3] = ...

        for (int j = 0; j < 4; ++j) {
            atomicAdd(&a[node * 4 + j], N[i] * N[j] / detJ);
        }

        float b_local = 0;
        for (int k = 0; k < 4; ++k) {
            b_local += N[k] * c[nodes[k]];
        }
        atomicAdd(&b[node], b_local / detJ);
    }
}

extern "C" __global__ void kernel_entry(float* a, float* b, const float* c, const int* d, int grid_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < grid_size) {
        updateElement(a, b, c, d, idx);
    }
}
