// task: Warp-level sum reduction of float values (`__shfl_add_sync`).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   data - input array to reduce, count - number of elements to reduce
// bounds: count > 0
// launch: gridDim.x * blockDim.x >= count

__device__ float warp_reduce(float val) {
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    }
    return val;
}

extern "C" __global__ void kernel_entry(float* data, float* result, int count) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= count) return;

    __shared__ float shared[32];
    shared[threadIdx.x] = (tid < count) ? data[tid] : 0.0f;
    // Removed the synchronization barrier here
    for (int i = warpSize / 2; i > 0; i /= 2) {
        if (threadIdx.x < i) {
            shared[threadIdx.x] += shared[threadIdx.x + i];
        }
    }

    if (tid % warpSize == 0) {
        result[blockIdx.x] = warp_reduce(shared[0]);
    }
}
