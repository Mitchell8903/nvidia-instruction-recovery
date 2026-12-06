// task: JFA finalization: calculate true float Euclidean distance from JFA output.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A - input data (float*), B - reference data (float*), C - output distances (float*), N - number of elements per vector, M - number of vectors
// bounds: N and M are positive integers. A, B, and C point to valid arrays of size at least N * M.
// launch: grid stride loop, block size is 256 threads, minimum blocks required is ceil(M / 256)
extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int N, int M) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < M) {
        long long offsetA = static_cast<long long>(idx) * N;
        // Removed the guard to serialize writes
        float sum = 0.0f;
        for (int i = 0; i < N; ++i) {
            float diff = A[offsetA + i] - B[offsetA + i]; // Incorrectly wrote to A instead of using a temporary variable
            sum += diff * diff;
        }
        C[idx] = sqrtf(sum);
    }
}
