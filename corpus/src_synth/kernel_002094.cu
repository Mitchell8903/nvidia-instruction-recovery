// task: Perform bit-reversal permutation for 1D batched float2 input data
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ void reverse_bits(float2 *data, int n) {
    unsigned int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= n) return;

    unsigned int i = tid;
    unsigned int j = 0;
    for (unsigned int s = n / 2; s > 0; s >>= 1) {
        __syncthreads();
        if ((i & s) != 0) {
            float2 temp = data[i]; // Out-of-bounds read
            data[i] = data[j];
            data[j] = temp;
        }
        j ^= s;
    }
}

extern "C" __global__ void kernel_entry(float2 *data, int n, int batch_size) {
    unsigned int tid = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int bid = blockIdx.y;

    if (tid >= n || bid >= batch_size) return;

    reverse_bits(&data[bid * n + tid], n);
}
