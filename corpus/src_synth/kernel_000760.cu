// task: Sparse matrix density calculation (int)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   data - input sparse matrix data as int
// bounds: n - number of non-zero elements, size - total number of elements in the matrix
// launch: (n + blockDim.x - 1) / blockDim.x threads per block

__device__ int calculateDensity(int* data, int n) {
    __shared__ int sharedData[256];
    int idx = threadIdx.x;
    sharedData[idx] = 0;

    if (idx < n) {
        sharedData[idx] = data[idx];
    }
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (idx < stride && idx + stride < blockDim.x) {
            sharedData[idx] += sharedData[idx + stride]; // Removed atomicAdd
        }
        __syncthreads();
    }

    return sharedData[0];
}

extern "C" __global__ void kernel_entry(int* data, int* density, int n, int size) {
    if (blockIdx.x * blockDim.x + threadIdx.x < n) {
        density[blockIdx.x] = calculateDensity(data + blockIdx.x * blockDim.x, min(n - blockIdx.x * blockDim.x, blockDim.x));
    }
}
