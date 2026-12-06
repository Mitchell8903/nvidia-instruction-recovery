// task: Binary search `half` array for exact match
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* half, float target, int size, bool* result) {
    const long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= size) return;

    __shared__ float shared_half[256];
    if (threadIdx.x < 128 && index < size) shared_half[threadIdx.x] = half[index];
    __syncthreads();

    const int half_size = blockDim.x / 2;
    for (int stride = half_size; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride && threadIdx.x + stride < 128) {
            if (shared_half[threadIdx.x] == target) shared_half[threadIdx.x] = 1.0f;
            else shared_half[threadIdx.x] = 0.0f;
        }
        __syncthreads();
        if (stride > 1 && threadIdx.x < stride / 2) {
            shared_half[threadIdx.x] += shared_half[threadIdx.x + stride];
        }
        __syncthreads();
    }

    result[index] = (threadIdx.x == 0 && shared_half[0] == 1.0f);
}
