// task: Compute 2D auto-correlation function (float32, for texture analysis)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   data - input data array, size - number of elements in the array
// bounds: size > 0
// launch: grid stride loop, block size 1D

__device__ float dotProduct(float* a, float* b, int n) {
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* data, int size, float* output) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= size) return;

    float mean = 0.0f;
    for (long long i = 0; i < size; ++i) {
        mean += data[i];
    }
    mean /= size;

    __shared__ float shared[256];
    shared[threadIdx.x] = data[index];
    __syncthreads();

    if (threadIdx.x < blockDim.x - 1) {  // Divergent branch at the barrier
        output[index] = dotProduct(shared, &data[index], blockDim.x);
    } else {
        output[index] = 0.0f;
    }
}
