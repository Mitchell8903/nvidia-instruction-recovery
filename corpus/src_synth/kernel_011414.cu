// task: Max reduction of 1D float array with `__ldg` reads
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   arr (input array), n (number of elements)
// bounds: arr is a valid pointer, n > 0
// launch: gridDim.x * blockDim.x >= n

__device__ float ldg(float* ptr) {
    return __ldg(ptr);
}

extern "C" __global__ void kernel_entry(float* arr, float* result, int n) {
    extern __shared__ float s_data[];

    long long tid = threadIdx.x;
    long long total_threads = blockDim.x * gridDim.x;

    s_data[tid] = 0.0f;

    while (tid < n) {
        s_data[tid] = ldg(&arr[tid]);
        tid += blockDim.x;
    }

    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 32; stride >>= 1) {
        if (tid < stride) {
            s_data[tid] = fmaxf(s_data[tid], s_data[tid + stride]);
        }
        __syncthreads();
    }

    tid *= 2;
    if (tid < blockDim.x && tid + 1 < blockDim.x) {
        s_data[tid] = fmaxf(s_data[tid], s_data[tid + 1]);
    }

    __syncthreads();

    if (tid == 0) {
        s_data[0] = fmaxf(s_data[0], s_data[32]);
    }
    __syncthreads();

    if (threadIdx.x < 16) {
        s_data[threadIdx.x] = fmaxf(s_data[threadIdx.x], s_data[threadIdx.x + 16]);
    }

    // Injected barrier divergence
    if (tid % 2 == 0) {
        __syncthreads();
    }

    __syncthreads();

    if (tid == 0) {
        result[gridDim.x - 1] = s_data[0];
    }
}
