// task: Compute 2D batched C2R float IFFT (row-column)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   in: input complex 2D array, out: output real 2D array, N: size of each dimension, batch: number of batches
// bounds: N > 0, batch > 0
// launch: gridDim.x * blockDim.x >= batch, gridDim.y * blockDim.y >= N
extern "C" __global__ void kernel_entry(float* in, float* out, int N, int batch) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch) return;

    for (int n = 0; n < N; ++n) {
        long long row_idx = idx * N + n;
        __syncthreads();
        float real = 0.0f, imag = 0.0f;
        for (int m = 0; m <= N; ++m) { // Change this line
            long long col_idx = n * N + m;
            real += in[row_idx * 2] * cos(2 * M_PI * m * n / N) - in[row_idx * 2 + 1] * sin(2 * M_PI * m * n / N);
            imag += in[row_idx * 2] * sin(2 * M_PI * m * n / N) + in[row_idx * 2 + 1] * cos(2 * M_PI * m * n / N);
        }
        __syncthreads();
        out[row_idx] = real;
    }
}
