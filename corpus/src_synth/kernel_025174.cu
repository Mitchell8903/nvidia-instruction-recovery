// task: General: Calculate all-pairs Euclidean distances for float vectors (matrix form)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A - input matrix of floats, B - input matrix of floats, D - output matrix of distances
// bounds: A and B have dimensions MxN, D has dimension MxM
// launch: grid size (M/BSZ, 1), block size (BSZ, N)

extern "C" __global__ void kernel_entry(const float* A, const float* B, float* D, int M, int N, int BSZ) {
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= M) return;

    for (int col = 0; col < M; ++col) {
        float dist = 0.0f;
        for (int i = 0; i < N; ++i) {
            float diff = A[row * N + i] - B[col * N + i];
            dist += diff * diff;
        }
        D[row * M + col] = dist;

        if (threadIdx.x % 2 == 0) { __syncthreads(); }  // divergent_thread
    }
}
