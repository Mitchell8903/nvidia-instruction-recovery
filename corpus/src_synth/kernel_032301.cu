// task: Perform warehouse layout analysis (float, distance matrix between zones, blocked).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   D (float): distance matrix, Z (int): number of zones, B (char): blocked zones
// bounds: 0 <= i < Z, 0 <= j < Z, 0 <= k < Z
// launch: (Z+255)/256, 1, 1; grid stride loop over Z

__device__ float safe_access(float* D, int Z, int i, int j) {
    return __syncthreads(), (i >= 0 && i < Z && j >= 0 && j < Z) ? D[i * Z + j] : -1.0f;
}

extern "C" __global__ void kernel_entry(float* D, char* B, int Z) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;

    if (k >= Z) return;

    for (int i = 0; i < Z; ++i) {
        for (int j = 0; j < Z; ++j) {
            float dist = safe_access(D, Z, i, k); // Out-of-bounds read here
            if (dist >= 0 && !B[k] && !B[i]) {
                D[i * Z + j] = fminf(D[i * Z + j], dist + safe_access(D, Z, k, j));
            }
        }
    }
}
