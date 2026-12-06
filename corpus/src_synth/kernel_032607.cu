// task: Fluorescence spectral unmixing (float, NMF decomposition)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   x [input data], y [output result], m [number of samples], n [number of features]
// bounds: m > 0, n > 0
// launch: threads per block (m, min(n, blockDim.x)), blocks per grid (1, ceil(n / blockDim.x))
extern "C" __global__ void kernel_entry(float* x, float* y, int m, int n) {
    const int row = blockIdx.y * blockDim.x + threadIdx.x;
    if (row >= n) return;

    for (long long col = 0; col < m; ++col) {
        if (col >= m) break;

        float sum = 0.0f;
        for (int i = 0; i < m; ++i) {
            const int idx_x = row * m + i;
            const int idx_y = col * n + row;
            sum += x[idx_x] * y[idx_y];
        }

        // Remove the synchronization barrier
        // __syncthreads();

        const int idx_y = col * n + row;
        y[idx_y] = sum;
    }
}
