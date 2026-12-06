// task: Quantized GEMM with per-channel scales/offsets (int8 input, int8 output).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A [input matrix, int8], B [input matrix, int8], C [output matrix, int8]
// bounds: A and B must have dimensions that allow GEMM multiplication, C must be large enough to hold the result.
// launch: gridDim.x * blockDim.x = M, gridDim.y * blockDim.y = K, gridDim.z * blockDim.z = N

extern "C" __global__ void kernel_entry(const int8_t* A, const int8_t* B, int8_t* C,
                                         const float* scales, const float* offsets,
                                         int M, int K, int N) {
    // Calculate global indices
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long idy = blockIdx.y * blockDim.y + threadIdx.y;
    long long idz = blockIdx.z * blockDim.z + threadIdx.z;

    if (idx >= M || idz >= N) return;

    int8_t C_val = 0;
    for (int i = 0; i < K; ++i) {
        // Bounds check for A and B
        if (idy >= M || idx >= K || i >= K) continue;
        float val_A = static_cast<float>(A[idy * K + idx]);
        float val_B = static_cast<float>(B[i * N + idz]);

        // Apply scale and offset
        float scaled_val = scales[i] * (val_A - offsets[i]);
        C_val += static_cast<int8_t>(scaled_val);
    }

    // Bounds check for C
    if (idy < M && idx < K && idz < N) {
        C[idy * N + idz] = C_val;  // Removed atomic operation to introduce WAW race
    }
}
