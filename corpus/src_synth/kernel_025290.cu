// task: General: Compute the mode of an int array using a hash-based approach
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   data - input array, n - number of elements in the array
// bounds: n > 0, data[i] is within the range of [-2^31, 2^31-1]
// launch: grid size and block size must be such that gridDim.x * blockDim.x >= n

__device__ __forceinline__ int atomicMaxInt(volatile int* address, int value) {
    return atomicMax((int*)address, value);
}

extern "C" __global__ void kernel_entry(int* data, int n) {
    extern __shared__ int shared[256];
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid >= n) return;

    shared[tid] = 0;
    __syncthreads();

    // Injected WAW data race: remove atomicAdd
    shared[data[gid]]++;  // Non-atomic write

    __syncthreads();

    int max_count = -1;
    int mode = data[0];
    for (int i = 0; i < 256; ++i) {
        if (shared[i] > max_count) {
            max_count = shared[i];
            mode = i;
        }
    }

    __syncthreads();
}
