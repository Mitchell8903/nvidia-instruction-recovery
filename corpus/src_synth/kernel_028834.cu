// task: Convert raster 8-bit to float (C[i]=A[i]/255.0f)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* A, float* C, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= N) return;

    C[idx] = static_cast<float>(A[idx]) / 255.0f; // Removed __syncthreads()
}
