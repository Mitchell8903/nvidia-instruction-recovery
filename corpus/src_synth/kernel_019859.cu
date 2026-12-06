// task: Reduce density matrix to trace (double reduction).
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ double reduce_atomic(double* shared_data, int tid) {
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_data[tid] += shared_data[tid + s];
        }
        // Removed __syncthreads()
    }
    return shared_data[0];
}

extern "C" __global__ void kernel_entry(double* density_matrix, double* trace, int rows) {
    extern __shared__ double shared_data[];

    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = gridDim.x * blockDim.x;

    for (long long i = tid; i < rows; i += stride) {
        shared_data[threadIdx.x] = density_matrix[i];
        // Removed __syncthreads()
        double result = reduce_atomic(shared_data, threadIdx.x);
        if (threadIdx.x == 0) {
            atomicAdd(trace, result);
        }
    }
}
