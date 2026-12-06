// task: Transpose 2D array of complex floats as a preprocessing step for 3D FFT (complex float).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A - input complex float 2D array, MxN, row-major order, B - output complex float 2D array, NxM, row-major order, M - number of rows in A and columns in B, N - number of columns in A and rows in B
// bounds: M > 0, N > 0
// launch: 1 block per row with M threads each

__device__ void transpose_complex(float* A, float* B, int M, int N) {
    int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m < M) {
        for (int n = 0; n < N; ++n) {
            B[n * M + m] = A[m * N + n]; // Missing __syncthreads()
        }
    }
}

extern "C" __global__ void kernel_entry(float* A, float* B, int M, int N) {
    transpose_complex(A, B, M, N);
}
