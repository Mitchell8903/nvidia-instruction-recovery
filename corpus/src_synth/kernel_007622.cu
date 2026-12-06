// task: Scan cell occupancy counts to get cell start indices using a prefix sum (int)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   int* count - input array of cell occupancy counts, char* indices - output array of cell start indices
// bounds: count and indices are at least gridDim.x * blockDim.x elements long
// launch: gridDim.x * blockDim.x >= max number of cells

__device__ __forceinline__ void prefix_sum(int& value) {
    int temp = value;
    __syncthreads();
    for (int stride = 1; stride < blockDim.x; stride *= 2) {
        if ((threadIdx.x + stride) < blockDim.x) {
            temp += __shfl_up_sync(0xFFFFFFFF, temp, stride);
        }
        // Introduce barrier divergence by moving the sync inside a conditional block
        if (threadIdx.x % 2 == 0) {
            __syncthreads();
        }
    }
    value = temp;
}

extern "C" __global__ void kernel_entry(int* count, char* indices) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    prefix_sum(count[idx]);

    if (threadIdx.x == 0) {
        indices[idx] = static_cast<char>(count[idx]);
    }
}
