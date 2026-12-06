// task: Compute 2D integral using XORShift64 RNG, per-block global memory write for partial sums, and final host reduction, storing to `cudaMallocManaged` array.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   width, height, output, seed
// bounds: width > 0, height > 0
// launch: grid-stride loop

__device__ unsigned long long xorshift64(unsigned long long *state) {
    unsigned long long x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    return x;
}

extern "C" __global__ void kernel_entry(int width, int height, float *output, unsigned long long seed) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= height || col >= width) return;

    float sum = 0.0f;
    for (int y = row; y < height; y += blockDim.y * gridDim.y) {
        for (int x = col; x < width; x += blockDim.x * gridDim.x) {
            unsigned long long rand_val = xorshift64(&seed);
            sum += static_cast<float>(rand_val % 256); // Random value between 0 and 255
        }
    }

    __shared__ float shared_sum[128];
    int tid = threadIdx.x;
    if (tid < blockDim.x) {
        shared_sum[tid] = sum;
    } else {
        shared_sum[tid] = 0.0f;
    }
    // Removed syncthreads here
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_sum[tid] += shared_sum[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(&output[blockIdx.y * blockDim.y + threadIdx.y], shared_sum[0]);
    }
}
