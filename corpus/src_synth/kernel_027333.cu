// task: Perform Inverse Zig-zag scan on 8x8 block (int, in-place, using shared memory)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int *data) {
    __shared__ int shared[64];

    long long idx = blockIdx.x * blockDim.x * blockDim.y + threadIdx.y * blockDim.x + threadIdx.x;
    shared[threadIdx.y * blockDim.x + threadIdx.x] = data[idx];
    
    // Removed the sync here
    for (int s = 1; s < blockDim.x * blockDim.y; s *= 2) {
        if (threadIdx.y * blockDim.x + threadIdx.x >= s && (threadIdx.y * blockDim.x + threadIdx.x - s) % (2 * s) == 0) {
            shared[threadIdx.y * blockDim.x + threadIdx.x] += shared[(threadIdx.y * blockDim.x + threadIdx.x - s)];
        }
    }

    // Added the sync here
    __syncthreads();

    data[idx] = shared[threadIdx.y * blockDim.x + threadIdx.x];
}
