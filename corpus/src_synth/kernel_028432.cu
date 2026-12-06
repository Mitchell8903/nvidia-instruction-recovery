// task: Warp-level float dot product using shared memory for intermediate sums
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* a, float* b, float* result, int n) {
    const int warp_size = 32;
    const int tid = threadIdx.x;
    const int wid = threadIdx.y;
    const int bid = blockIdx.x;

    __shared__ float s_a[warp_size];
    __shared__ float s_b[warp_size];

    int idx = bid * blockDim.x * blockDim.y + wid * blockDim.x + tid;
    if (idx >= n) return;

    s_a[tid] = a[idx];
    s_b[tid] = b[idx];
    __syncthreads();

    float sum = 0.0f;
    for (int i = tid; i <= warp_size; i += warp_size) { // Change '<' to '<='
        sum += s_a[i] * s_b[i]; // Change 'i' to 'i + 1'
    }
    __syncwarp();

    if (tid == 0) {
        atomicAdd(result + bid, sum);
    }
}
