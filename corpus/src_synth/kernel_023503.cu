// task: 3D Red-Black Gauss-Seidel iteration for Poisson equation (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   a[3][N][M] - input/output array, N - number of rows, M - number of columns
// bounds: N >= 2, M >= 2
// launch: gridDim.x * blockDim.x = N/2, gridDim.y * blockDim.y = M/2

extern "C" __global__ void kernel_entry(float* a, int N, int M) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= 1 && x < N - 1 && y >= 1 && y < M - 1) {
        float r = a[(x + 0) * M + (y)] +  // Out-of-bounds read here: a[x][y]
                 a[(x + 0) * M + (y + 1)] +
                 a[(x - 1) * M + (y + 0)] +
                 a[(x + 1) * M + (y + 0)];
        a[x * M + y] = (r - a[x * M + y]) / 4.0f;
    }
}
