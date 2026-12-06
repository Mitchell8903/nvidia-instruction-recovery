// task: Raster element-wise tangent (C[i]=tan(A[i]), float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* C, const float* A, int N) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= static_cast<long long>(N)) return;

    // Removed __syncthreads()
    C[i] = tan(A[i]);
}
