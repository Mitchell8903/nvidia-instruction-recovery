// task: Perform Zig-zag scan on 8x8 block (int, in-place, using shared memory)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   data - pointer to input/output array
// bounds: data points to an array of size at least 64 elements
// launch: gridDim.x * blockDim.x >= 8 and gridDim.y * blockDim.y >= 8

__device__ __forceinline__ int zigzag(int idx) {
    int row = idx / 8;
    int col = idx % 8;
    return (row & 1) ? ((7 - col) + row * 8) : (col + row * 8);
}

extern "C" __global__ void kernel_entry(int* data) {
    extern __shared__ int shared[];
    
    int globalIdx = threadIdx.x + blockIdx.x * blockDim.x;
    if (globalIdx >= 64) return;

    // Load data into shared memory
    shared[zigzag(globalIdx)] = data[globalIdx];
    __syncthreads();

    // Zig-zag scan in shared memory
    int val = shared[threadIdx.x + zigzag(0)];
    for (int i = 1; i < 8; ++i) {
        int nextVal = shared[threadIdx.x + zigzag(i)]; // Swap order of read and write
        if (val > nextVal) {
            shared[threadIdx.x + zigzag(i)] = val;
            val = nextVal;
        }
    }

    // Write result back to global memory
    data[globalIdx] = shared[threadIdx.x + zigzag(7)];
}
