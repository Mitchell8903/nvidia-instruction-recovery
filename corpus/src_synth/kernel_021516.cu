// task: Update half precision leader salp position with shared memory for bounds
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   pos (char4*): pointer to particle positions
// bounds: grid size is 1024x1024, block size is 32x32
// launch: 1D grid with 32 blocks

__device__ __forceinline__ float hadd(float a, float b) {
    return a + b;
}

extern "C" __global__ void kernel_entry(char4* pos) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    extern __shared__ float shared_pos[];

    if (idx < 1024 * 1024) {
        // Load data into shared memory
        shared_pos[threadIdx.x] = pos[idx].x;
        __syncthreads();

        // Perform operations using shared memory
        for (int i = blockDim.x / 2; i > 0; i /= 2) {
            if (threadIdx.x < i) {
                shared_pos[threadIdx.x] = hadd(shared_pos[threadIdx.x], shared_pos[threadIdx.x + i]);
            }
            __syncthreads();
        }

        // Introduce barrier divergence
        if (threadIdx.x % 2 == 0) { __syncthreads(); }

        // Write result back to global memory
        pos[idx].x = shared_pos[0];
    }
}
