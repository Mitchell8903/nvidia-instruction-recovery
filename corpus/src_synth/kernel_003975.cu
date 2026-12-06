// task: Triangle counting on `int8` adjacency matrix (int count)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A: int8_t* - input adjacency matrix, n*n
// bounds: n > 0, square matrix
// launch: grid stride loop, block size should be (32, 1, 1)

extern "C" __global__ void kernel_entry(int8_t* A, int n) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int count = 0;

    if (row < n) {
        for (int col = 0; col < n; ++col) {
            if (A[row * n + col] != 0) {
                for (int k = col + 1; k < n; ++k) {
                    if (A[col * n + k] != 0 && A[row * n + k] != 0) {
                        count++;
                    }
                }
            }
        }
    }

    __shared__ int shared_count[32];
    shared_count[threadIdx.x] = count;
    // Removed the sync here
    // __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_count[threadIdx.x] += shared_count[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        atomicAdd((int*)A, shared_count[0]);
    }
}
