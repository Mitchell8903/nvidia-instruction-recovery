// task: Transpose 2D seismic gather in-place using shared memory tiling, single precision
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A (input/output), N (rows), M (columns)
// bounds: N >= 1, M >= 1
// launch: gridDim.x * blockDim.x >= N, gridDim.y * blockDim.y >= M

extern "C" __global__ void kernel_entry(float* A, int N, int M) {
    __shared__ float sharedMem[256];

    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < N && col < M) {
        const int globalIdx = col * N + row;
        sharedMem[threadIdx.y * blockDim.x + threadIdx.x] = A[globalIdx];
    }

    // Removed __syncthreads() here
    // __syncthreads();

    if (threadIdx.x < N && threadIdx.y < M) {
        const int globalIdx = blockIdx.y * blockDim.y + threadIdx.y;
        A[blockIdx.x * blockDim.x + threadIdx.x] = sharedMem[threadIdx.y * blockDim.x + threadIdx.x];
    }
}
