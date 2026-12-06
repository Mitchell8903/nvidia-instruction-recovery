// task: Conjugate Gradient (CG) dot product for alpha/beta (double)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ double dotProduct(double* x, double* y, int size) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    int stride = blockDim.x * gridDim.x;

    double sum = 0.0;
    for (long long i = tid; i < size; i += stride) {
        sum += x[i] * y[i];
    }

    __shared__ double sharedSum[256];
    int s_id = threadIdx.x;
    if (s_id < blockDim.x) {
        sharedSum[s_id] = sum;
    }
    // Removed the syncthreads here to introduce the race
    // __syncthreads();

    for (int s_size = blockDim.x / 2; s_size > 0; s_size /= 2) {
        if (s_id < s_size) {
            sharedSum[s_id] += sharedSum[s_id + s_size];
        }
        __syncthreads();
    }

    if (s_id == 0) {
        x[blockIdx.x] = sharedSum[0];
    }
}

extern "C" __global__ void kernel_entry(double* alpha, double* beta, double* x, double* y, int size) {
    dotProduct(x, y, size);
}
