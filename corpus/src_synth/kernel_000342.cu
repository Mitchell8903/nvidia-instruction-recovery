// task: QR decomposition: Gram-Schmidt process for one column (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* A, float* Q, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Initialize the orthogonal matrix Q
    for (int i = 0; i < n; ++i) {
        Q[i * n + idx] = (i == idx ? 1.0f : 0.0f);
    }

    float* col = A + idx * n;
    float norm = 0.0f;

    // Compute the norm of the column
    for (int i = 0; i < n; ++i) {
        norm += col[i] * col[i];
    }
    norm = sqrtf(norm);

    // Remove the synchronization barrier here
    // __syncthreads();

    // Normalize the column and store in Q
    if (norm != 0.0f) {
        for (int i = 0; i < n; ++i) {
            Q[i * n + idx] /= norm;
        }
    }

    __syncthreads();
}
