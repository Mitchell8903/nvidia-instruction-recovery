// task: Vector norm-2 squared (double, global reduction)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   vec - input vector of double values
// bounds: vec_size is a positive integer
// launch: grid-stride loop with block size 256

extern "C" __global__ void kernel_entry(const double* vec, double* norm_sq, int vec_size) {
    __shared__ double shared_data[256];

    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    double thread_val = 0.0;

    if (index < vec_size) {
        thread_val = vec[index] * vec[index];
    }

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        __syncthreads();
        if (threadIdx.x < s) {
            thread_val += __shfl_down_sync(0xFFFFFFFF, thread_val, s);
        }
        __syncthreads();
    }

    shared_data[threadIdx.x] = thread_val;
    __syncthreads();

    if (threadIdx.x == 0) {
        double sum = 0.0;
        for (int i = 0; i < blockDim.x / 256 + 1; ++i) {
            sum += shared_data[i * 256 + threadIdx.x]; // oob read here
        }
        norm_sq[blockIdx.x] = sum;
    }
}
