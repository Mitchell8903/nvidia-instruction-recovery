// task: Raster element-wise absolute value (C[i]=abs(A[i]), float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args: A[input] - input array of floats
// bounds: A is at least length N
// launch: grid size (N + 255) / 256, block size 256

__device__ float abs_value(float x) {
    return x < 0.0f ? -x : x;
}

extern "C" __global__ void kernel_entry(const float* A, float* C, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        C[idx] = abs_value(A[idx]); // Injected non-atomic write
    }
}
