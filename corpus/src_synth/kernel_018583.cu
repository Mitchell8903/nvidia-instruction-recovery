// task: Batched scatter of non-contiguous elements (half, atomic)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   indices - pointer to array of indices, type int*
//         values - pointer to array of values, type float*
//         data - pointer to target data array, type float*
// bounds: indices and values arrays must have the same length n.
// launch: grid size is (n+255)/256, block size is 256

__device__ void atomic_add(float* data, int index, float value) {
    atomicAdd(&data[index], value);
}

extern "C" __global__ void kernel_entry(int* indices, float* values, float* data, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n && threadIdx.x % 2 == 0) { // Introduce barrier divergence
        __syncthreads();
    }
    if (idx < n) {
        atomic_add(data, indices[idx], values[idx]);
    }
}
