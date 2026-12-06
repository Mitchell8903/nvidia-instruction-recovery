// task: Calculate N robot link inertia tensors in the world frame (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   M[0]: float* - output inertia tensors, size 3x3*M[1], M[2] = N
// bounds: M[1] >= 3*N, gridDim.x * blockDim.x >= N
// launch: M[3] = N, blockDim.x <= 32

extern "C" __global__ void kernel_entry(float* M) {
    const int N = M[2];
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // Example calculation: identity matrix for simplicity
    M[idx*9 + 0] = 1.0f; M[idx*9 + 1] = 0.0f; M[idx*9 + 2] = 0.0f;
    M[idx*9 + 3] = 0.0f; M[idx*9 + 4] = 1.0f; M[idx*9 + 5] = 0.0f;
    M[idx*9 + 6] = 0.0f; M[idx*9 + 7] = 0.0f; M[idx*9 + 8] = 1.0f;

    // Intentionally removed __syncthreads() to introduce a raw race condition
}
