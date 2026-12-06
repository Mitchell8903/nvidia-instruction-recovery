// task: Update an AMR grid by interpolating scalar values to newly refined cells (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   float* grid - input/output grid with scalar values, size is n*n*n
// bounds: grid indices are 0 to n-1
// launch: grid size must be a power of two

__device__ __forceinline__
float interpolate(float v000, float v001, float v010, float v011,
                  float v100, float v101, float v110, float v111) {
    return (v000 * 0.25f + v001 * 0.25f +
            v010 * 0.25f + v011 * 0.25f +
            v100 * 0.25f + v101 * 0.25f +
            v110 * 0.25f + v111 * 0.25f);
}

extern "C" __global__ void kernel_entry(float* grid, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n * n * n) return;

    // Calculate cube indices
    int i = idx / (n * n);
    int j = (idx - i * n * n) / n;
    int k = idx - i * n * n - j * n;

    // Check if the cell is newly refined
    if ((i & 1) == 0 && (j & 1) == 0 && (k & 1) == 0) {
        float v000 = grid[(i-1)*n*n + (j-1)*n + k-1];
        float v001 = grid[(i-1)*n*n + (j-1)*n + k  ];
        float v010 = grid[(i-1)*n*n + (j-1)*n + k+1];
        float v011 = grid[(i-1)*n*n + (j-1)*n + k+2];

        float v100 = grid[ i *n*n + (j-1)*n + k-1];
        float v101 = grid[ i *n*n + (j-1)*n + k  ];
        float v110 = grid[ i *n*n + (j-1)*n + k+1];
        float v111 = grid[ i *n*n + (j-1)*n + k+2];

        float v002 = grid[(i-1)*n*n +  j    *n + k-1];
        float v003 = grid[(i-1)*n*n +  j    *n + k  ];
        float v012 = grid[(i-1)*n*n +  j    *n + k+1];
        float v013 = grid[(i-1)*n*n +  j    *n + k+2];

        float v102 = grid[ i *n*n +  j    *n + k-1];
        float v103 = grid[ i *n*n +  j    *n + k  ];
        float v112 = grid[ i *n*n +  j    *n + k+1];
        float v113 = grid[ i *n*n +  j    *n + k+2];

        float v004 = grid[(i-1)*n*n + (j+1)*n + k-1];
        float v005 = grid[(i-1)*n*n + (j+1)*n + k  ];
        float v014 = grid[(i-1)*n*n + (j+1)*n + k+1];
        float v015 = grid[(i-1)*n*n + (j+1)*n + k+2];

        float v104 = grid[ i *n*n + (j+1)*n + k-1];
        float v105 = grid[ i *n*n + (j+1)*n + k  ];
        float v114 = grid[ i *n*n + (j+1)*n + k+1];
        float v115 = grid[ i *n*n + (j+1)*n + k+2];

        // Interpolate and update the value
        grid[idx] = interpolate(v000, v001, v010, v011,
                               v100, v101, v110, v111);
    }
}
