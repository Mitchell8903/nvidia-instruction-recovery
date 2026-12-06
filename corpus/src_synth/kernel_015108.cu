// task: Apply improved gauge actions with smeared links (double)
// injection_type: safe

#include <cuda_runtime.h>

// args:   gauge_links: double*, N: int, M: int
// bounds: gauge_links[N][M] is a 2D array of double values
// launch: (N+31)/32 * (M+31)/32, threads per block 32x32
extern "C" __global__ void kernel_entry(double* gauge_links, int N, int M) {
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    const int col = blockIdx.y * blockDim.x + threadIdx.x;

    if (row < N && col < M) {
        double smearing_factor = 0.5;
        gauge_links[row * M + col] *= smearing_factor;
    }
}
