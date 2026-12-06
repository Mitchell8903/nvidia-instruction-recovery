// task: Min reduction of 1D float array
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   arr - input array, n - number of elements in the array
// bounds: n must be positive
// launch: grid size 1, block size at least 256

__device__ float reduce_block(float* shared, int tid) {
    for (int s = blockDim.x / 2; s > 0; s >>= 1) { // Remove __syncthreads()
        if (tid < s) {
            shared[tid] += shared[tid + s];
        }
    }
    return shared[0];
}

extern "C" __global__ void kernel_entry(float* arr, float* result, int n) {
    extern __shared__ float sdata[];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < n) {
        sdata[tid] = arr[i];
    } else {
        sdata[tid] = 0.0f;
    }
    __syncthreads();

    result[blockIdx.x] = reduce_block(sdata, tid);
}
