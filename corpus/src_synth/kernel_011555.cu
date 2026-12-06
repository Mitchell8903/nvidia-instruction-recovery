// task: Reduction to calculate product of elements in a double array
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* input, double* output, int size) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= static_cast<long long>(size)) return;

    double product = 1.0;
    for (long long i = index; i <= static_cast<long long>(size); i += gridDim.x * blockDim.x) { // Change i < size to i <= size
        product *= input[i];
    }

    __shared__ double shared_product[256];
    int tid = threadIdx.x;
    shared_product[tid] = product;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_product[tid] *= shared_product[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        output[blockIdx.x] = shared_product[0];
    }
}
