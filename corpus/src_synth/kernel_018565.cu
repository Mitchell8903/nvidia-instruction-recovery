// task: Scatter-add elements into a sparse matrix (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ void scatter_add(float* dest, const float* src, const int* indices, int size) {
    __shared__ float shared_dest[256];
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        shared_dest[threadIdx.x] = src[idx];
    }
    __syncthreads(); // Missing syncthreads here
    if (threadIdx.x < size && indices[idx] < 256) {
        atomicAdd(&dest[indices[idx]], shared_dest[threadIdx.x]);
    }
}

extern "C" __global__ void kernel_entry(float* d_dest, const float* d_src, const int* d_indices, int size) {
    scatter_add(d_dest, d_src, d_indices, size);
}
