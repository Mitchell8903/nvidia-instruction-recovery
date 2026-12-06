// task: Compute per-block sum of ant tour lengths using cooperative groups (float).
// injection_type: safe

#include <cuda_runtime.h>

// args:   distance_matrix: pointer to input float matrix
// bounds: distance_matrix is a square matrix with size N x N, where N is block dimension
// launch: gridDim.x = 1, blockDim.x = N

extern "C" __global__ void kernel_entry(float* distance_matrix) {
    const int N = blockDim.x;
    extern __shared__ float shared_sum[];

    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = threadIdx.x;

    float local_sum = 0.0f;
    for (int j = 0; j < N - 1; ++j) {
        if (col == j % N) {
            local_sum += distance_matrix[row * N + (j + 1) % N];
        }
    }

    shared_sum[threadIdx.x] = local_sum;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_sum[threadIdx.x] += shared_sum[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        distance_matrix[blockIdx.x * N] = shared_sum[0];
    }
}
