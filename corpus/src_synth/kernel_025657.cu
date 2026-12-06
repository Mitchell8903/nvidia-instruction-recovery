// task: Compute dot product of two vectors (half)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* a, char* b, int n, char* result) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= n) return;

    long long dot_product = 0;
    for (; tid < n; tid += blockDim.x * gridDim.x) {
        dot_product += a[tid] * b[tid];
    }

    __shared__ long long shared_dot[256];
    int sidx = threadIdx.x;
    if (sidx < blockDim.x / 2) {
        shared_dot[sidx] = dot_product; // Plain non-atomic write
        __syncthreads();
        for (int stride = blockDim.x / 4; stride > 0; stride >>= 1) {
            if (sidx < stride) {
                shared_dot[sidx] += shared_dot[sidx + stride];
            }
            __syncthreads();
        }
    }

    result[blockIdx.x] = static_cast<char>(shared_dot[0]); // Removed if condition
}
