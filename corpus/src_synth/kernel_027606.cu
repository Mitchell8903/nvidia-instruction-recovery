// task: Count non-zero coefficients in an 8x8 block (int16 input, warp-level count)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: input array of int16 values (8x8 block), stride: pitch of the input array
// bounds: input is always 8x8
// launch: 2D grid and block size must be 1

__device__ __forceinline__ int warpCountNonZero(int16_t* input, int32_t stride) {
    __shared__ int16_t shared[16];
    int tid = threadIdx.x;
    int row = tid / 4;
    int col = tid % 4;
    int globalIndex = (row * stride + col * 2);

    // Load data into shared memory
    if (tid < 8) {
        shared[tid] = input[globalIndex];
    }

    __syncthreads();

    // Count non-zero elements in the warp
    int count = __popc(shared[tid]);
    for (int offset = 1; offset <= 7; offset *= 2) {
        if (tid >= offset && tid - offset < 8) {
            count += __popc(shared[tid - offset]);
        }
        __syncthreads();
    }

    return count;
}

extern "C" __global__ void kernel_entry(int16_t* input, int32_t* output, int32_t stride) {
    int warpId = threadIdx.x / 4;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < 8 && col < 8) {
        output[row * stride + col] = warpCountNonZero(input + row * stride + col, stride);
    }
}
