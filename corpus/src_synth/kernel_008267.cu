// task: Normalize image pixel values (C[i]=(A[i]-min)/(max-min)) `float` out-of-place
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* A, float* C, int N) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    // Initialize shared memory
    __shared__ float s_A[256];
    s_A[threadIdx.x] = A[i];
    __syncthreads();

    // Find min and max in shared memory
    float local_min = s_A[0];
    float local_max = s_A[0];
    for (int j = 1; j < blockDim.x; ++j) {
        if (s_A[j] < local_min) local_min = s_A[j];
        if (s_A[j] > local_max) local_max = s_A[j];
    }
    __syncthreads();

    float min_val = local_min;
    float max_val = local_max;
    #pragma unroll
    for (int j = blockDim.x / 2; j > 0; j /= 2) {
        if (threadIdx.x < j) {
            if (s_A[threadIdx.x] < s_A[threadIdx.x + j]) {
                s_A[threadIdx.x] = s_A[threadIdx.x + j]; // Race condition here
            }
        }
        __syncthreads();
    }
    min_val = s_A[0];

    #pragma unroll
    for (int j = blockDim.x / 2; j > 0; j /= 2) {
        if (threadIdx.x < j) {
            if (s_A[threadIdx.x] > s_A[threadIdx.x + j]) {
                s_A[threadIdx.x] = s_A[threadIdx.x + j]; // Race condition here
            }
        }
        __syncthreads();
    }
    max_val = s_A[0];

    // Normalize pixel value
    C[i] = (A[i] - min_val) / (max_val - min_val);
}
