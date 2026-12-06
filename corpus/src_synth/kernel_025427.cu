// task: Compute gradient for Dense layer input (dX) (half, GEMM)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   dY - float*  [Output gradients]
//         Wt - float* [Transposed weights]
//         dX - float* [Input gradients]
// bounds: n - int     [Number of output neurons]
//         m - int     [Number of input neurons]
// launch: (m + 255) / 256, n
extern "C" __global__ void kernel_entry(const float* dY, const float* Wt, float* dX, int n, int m) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n) return;

    __shared__ float shared_dY[256];
    shared_dY[threadIdx.x] = dY[row * m + threadIdx.x];

    // Removed __syncthreads()
    for (int col = 0; col < m; ++col) {
        atomicAdd(&dX[col], shared_dY[col] * Wt[col]);
    }
}
