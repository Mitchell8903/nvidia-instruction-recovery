// task: Convert raster float to 8-bit (C[i]=clamp(A[i]*255.0f, 0, 255))
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float clampf(float value, float min, float max) {
    return fmaxf(fminf(value, max), min);
}

extern "C" __global__ void kernel_entry(const float* A, char* C, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= size) {
        return;
    }
    
    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }
    
    C[idx] = static_cast<char>(clampf(A[idx] * 255.0f, 0.0f, 255.0f));
}
