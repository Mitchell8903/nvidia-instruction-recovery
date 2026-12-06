// task: Diagonal score propagation using `__shfl_up_sync` and `__shfl_down_sync` within a warp (int)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* data, int width) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * width) return;

    // Convert 2D index to linear
    long long lin_idx = static_cast<long long>(idx / width) * width + idx % width;

    // Load shared memory with bounds checking
    __shared__ int s_data[32];
    if (idx < width * width) {
        s_data[threadIdx.x] = data[idx];
    }
    __syncthreads();

    // Diagonal score propagation within a warp using shfl_up and shfl_down
    for (int d = 1; d < 32; d *= 2) {
        int val = __shfl_up_sync(0xFFFFFFFF, s_data[threadIdx.x], d);
        s_data[threadIdx.x] += val;
        val = __shfl_down_sync(0xFFFFFFFF, s_data[threadIdx.x], d);
        s_data[threadIdx.x] += val;
    }
    __syncthreads();

    // Write back to global memory
    if (idx < width * width) {
        data[idx + 1] = s_data[threadIdx.x];  // Out-of-bounds write
    }
}
