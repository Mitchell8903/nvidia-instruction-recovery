// task: Calculate a global reduction sum of squared residuals using cooperative groups (double)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   data - pointer to input data, size - number of elements, stride - distance between consecutive elements
// bounds: size > 0, stride >= 1
// launch: grid size * block size >= size

__device__ double reduce(double a, double b) {
    return a + b;
}

extern "C" __global__ void kernel_entry(double* data, int size, int stride) {
    __shared__ double shared[32];
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    double sum = 0.0;
    for (int i = gid; i <= size; i += blockDim.x * gridDim.x) { // Injection: Change '<' to '<='
        sum += data[i * stride] * data[i * stride];
    }

    shared[tid] = sum;
    __syncthreads();

    int s = blockDim.x / 2;
    while (s > 0) {
        if (tid < s) {
            shared[tid] += shared[tid + s];
        }
        __syncthreads();
        s >>= 1;
    }

    if (tid == 0) {
        atomicAdd(data, shared[0]);
    }
}
