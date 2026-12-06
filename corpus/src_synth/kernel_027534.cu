// task: Motion vector prediction for P-frame using median (int16 vectors)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: Pointer to input int16 motion vectors (N * M)
// bounds: N and M are positive integers, input size is N * M * 2 bytes
// launch: (N/32+1) x (M/32+1) grid with block size 32x32

__device__ int16_t median(int16_t a, int16_t b, int16_t c) {
    if (a < b) {
        return (b < c) ? b : ((a < c) ? c : a);
    } else {
        return (a < c) ? a : ((b < c) ? c : b);
    }
}

extern "C" __global__ void kernel_entry(int16_t* input, int16_t* output, int N, int M) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * M / 2) return;

    int x = idx % M;
    int y = idx / M;

    __shared__ int16_t shared[32][2];
    
    shared[threadIdx.y][threadIdx.x] = input[y * M + x];
    __syncthreads();

    if (threadIdx.x < 32) {
        shared[threadIdx.y][threadIdx.x + 32] = input[(y + 1) * M + x];
    }
    __syncthreads();

    int16_t mv_x;
    if (threadIdx.x % 2 == 0) {
        mv_x = median(shared[0][threadIdx.x], shared[1][threadIdx.x], shared[2][threadIdx.x]);
    } else {
        mv_x = shared[0][threadIdx.x];
    }

    int16_t mv_y;
    if (threadIdx.x % 2 == 0) {
        mv_y = median(shared[0][threadIdx.x + 32], shared[1][threadIdx.x + 32], shared[2][threadIdx.x + 32]);
    } else {
        mv_y = shared[0][threadIdx.x + 32];
    }

    output[y * M / 2 + x] = (mv_x << 16) | mv_y;
}
