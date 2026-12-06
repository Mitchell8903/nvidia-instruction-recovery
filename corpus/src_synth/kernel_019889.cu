// task: Sum contributions to the exchange matrix (double, atomic add).
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    double *exchange_matrix, 
    int rows, 
    int cols, 
    double *contributions, 
    int num_contribs
) {
    long long row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= static_cast<long long>(rows)) return;

    for (int i = 0; i < num_contribs; ++i) {
        long long col = static_cast<long long>(contributions[i * 2]) * cols + static_cast<long long>(contributions[i * 2 + 1]);
        if (col >= 0 && col < static_cast<long long>(cols)) {
            atomicAdd(&exchange_matrix[row * cols + col], contributions[i * 2 + 2]);
        }
    }

    // Removed __syncthreads()
}
