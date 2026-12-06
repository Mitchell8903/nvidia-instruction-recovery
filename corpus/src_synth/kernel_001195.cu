// task: Fused element-wise operations: (A+B)*(C+D), float32.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A[input], B[input], C[input], D[input], E[output]
// bounds: A, B, C, D have dimensions (nx, ny)
// launch: Grid size is (ceil(nx/256), ceil(ny/256)), block size is (256, 16)

extern "C" __global__ void kernel_entry(const float* A, const float* B, const float* C, const float* D, float* E) {
    int nx = blockDim.x * gridDim.x;
    int ny = blockDim.y * gridDim.y;

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= nx || y >= ny) return;

    long long idx = static_cast<long long>(y) * nx + x;

    float a = A[idx];
    float b = B[idx];
    float c = C[idx];
    float d = D[idx];

    __syncthreads();  // Removed the synchronization barrier

    E[idx] = (a + b) * (c + d);
}
