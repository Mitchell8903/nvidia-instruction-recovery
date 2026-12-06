// task: General: Compute L1 norm of a float vector
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   ptr - input float array
// bounds: *ptr is at least size N
// launch: 1 block, N threads
extern "C" __global__ void kernel_entry(const float* ptr, float* result) {
    const int N = gridDim.x * blockDim.x;
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Initialize shared memory
    extern __shared__ float shmem[];
    float sum = 0.0f;

    if (idx < N) {
        sum += ptr[idx];
    }

    // Reduce within block
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) {
            sum += shmem[threadIdx.x + stride];
        }
        __syncthreads();
    }

    // Write result to shared memory
    if (threadIdx.x == 0) {
        shmem[0] = sum;
    }
    __syncthreads();

    // Reduce across blocks
    if (blockIdx.x == 0) {
        for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
            if (threadIdx.x < stride) {
                shmem[threadIdx.x] += shmem[threadIdx.x + stride];
            }
            __syncthreads();
        }

        // Write final result to global memory
        if (threadIdx.x == 0) {
            *result = shmem[0];
        }
    }
}
