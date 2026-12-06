// task: Linear search `int` array for first occurrence using texture memory (read-only cache)
// injection_type: safe

// args:   arr: input array, n: size of array, target: value to search for
// bounds: 0 <= n <= 1024*1024, 0 <= target < INT_MAX
// launch: gridSize = (n + blockDim.x - 1) / blockDim.x

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int *arr, int n, int target, int *result) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    int val = arr[idx];
    bool found = (val == target);

    // Write result to shared memory
    extern __shared__ char shmem[];
    int *sh_val = reinterpret_cast<int *>(shmem);
    sh_val[threadIdx.x] = found;
    __syncthreads();

    // Reduce in shared memory
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sh_val[threadIdx.x] |= sh_val[threadIdx.x + s];
        }
        __syncthreads();
    }

    // Write result to global memory
    if (threadIdx.x == 0 && sh_val[0]) {
        atomicMin(result, idx);
    }
}
