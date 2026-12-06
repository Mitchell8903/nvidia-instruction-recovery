// task: Calculate variance inflation factors (VIF) for multicollinearity detection (float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   x - input data matrix (float*), n - number of rows, p - number of columns
// bounds: n > 0, p > 1
// launch: min_blocks = ceil(n / 256.0), max_threads_per_block = 256
extern "C" __global__ void kernel_entry(float* x, int n, int p) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n * p) return;

    int row = idx / p;
    int col = idx % p;

    float sum_of_squares = 0.0f;
    for (int i = 0; i < p; ++i) {
        float value = x[row * p + i];
        sum_of_squares += value * value;
    }

    __syncthreads(); // Removed to introduce race

    float vif = 1.0f / (1.0f - sum_of_squares);
    x[idx] = vif;

    __syncthreads();
}
