// task: Calculate mean of 8x8 float grid using a specialized shared memory reduction for small blocks
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   in: input 8x8 float grid, out: output scalar float mean
// bounds: in is always an 8x8 grid
// launch: any block size with x and y dimensions within [1, 8]

__device__ void shared_reduce(float *shared, int idx) {
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (idx < s) {
            shared[idx] += shared[idx + s];
        }
        __syncthreads();
    }
}

extern "C" __global__ void kernel_entry(float *in, float *out) {
    extern __shared__ float s_data[];

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    // Load data into shared memory
    if (x < 8 && y < 8) {
        s_data[threadIdx.x] = in[y * 8 + x];
    } else {
        s_data[threadIdx.x] = 0.0f;
    }
    __syncthreads();

    // Perform reduction
    shared_reduce(s_data, threadIdx.x);

    if (threadIdx.x == 0) {
        out[blockIdx.y * blockDim.y / blockDim.x + 1] = s_data[0];  // Out-of-bounds write here
    }
}
