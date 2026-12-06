// task: Reverse order of elements in a float embedding vector
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   data (input float array), size (int)
// bounds: size > 0
// launch: grid stride loop, size <= 1024 * blockDim.x

__device__ void reverse(float* data, int size) {
    extern __shared__ float s_data[];
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid < size) {
        s_data[tid] = data[gid];
    }
    __syncthreads();

    int start = blockIdx.x * blockDim.x;
    int end = min(start + blockDim.x, size);
    for (; start < end; ++start) {
        data[start] = s_data[size - 1 - start]; // WAW race here
    }
}

extern "C" __global__ void kernel_entry(float* data, int size) {
    reverse(data, size);
}
