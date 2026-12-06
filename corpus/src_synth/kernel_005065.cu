// task: Search `float` array for longest sequence of increasing elements
// injection_type: safe

#include <cuda_runtime.h>

// args:   float* arr - input array, int n - number of elements in array
// bounds: n > 0
// launch: 1 block, 256 threads per block

__device__ __forceinline__ bool is_increasing(float a, float b) {
    return a < b;
}

extern "C" __global__ void kernel_entry(float* arr, int n, int* result) {
    extern __shared__ float s_arr[];
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    if (gid < n) {
        s_arr[tid] = arr[gid];
    }
    __syncthreads();

    // Find longest sequence of increasing elements in shared memory
    int max_len = 1;
    int len = 1;
    for (int i = 1; i < blockDim.x && i + tid < n; ++i) {
        if (is_increasing(s_arr[tid], s_arr[tid + i])) {
            len++;
        } else {
            len = 1;
        }
        max_len = max(max_len, len);
    }

    // Reduce the result across threads
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (tid < stride) {
            max_len = max(max_len, __shfl_xor_sync(0xFFFFFFFF, max_len, stride));
        }
        __syncthreads();
    }

    // Write result to global memory
    if (tid == 0) {
        result[blockIdx.x] = max_len;
    }
}
