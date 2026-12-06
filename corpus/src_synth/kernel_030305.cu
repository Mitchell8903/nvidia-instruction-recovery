// task: FEM assemble global mass matrix using atomics (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A - output mass matrix, b - input vector, n - size of the system
// bounds: n > 0
// launch: gridDim.x * blockDim.x >= n

extern "C" __global__ void kernel_entry(float* A, float* b, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    __shared__ float shared_b[256];
    shared_b[threadIdx.x] = b[idx];
    __syncthreads();

    for (int j = 0; j < n; ++j) {
        if (j >= blockDim.x) break;
        // Injected WAW data race: plain write instead of atomicAdd
        A[idx * n + j] += shared_b[j]; // Removed atomicAdd and replaced with a plain write
    }
}
