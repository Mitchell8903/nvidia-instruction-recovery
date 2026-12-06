// task: Exclusive prefix sum of 1D long long array using shared memory
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(long long* input, long long* output, int N) {
    // args:   input - the input array, output - the output array, N - number of elements in the arrays
    // bounds: 0 <= i < N for all accesses to input and output
    // launch: grid size (N + blockDim.x - 1) / blockDim.x

    extern __shared__ long long sdata[];

    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid >= N) return;

    sdata[tid] = input[gid];
    __syncthreads();

    for (int s = 1; s < blockDim.x; s *= 2) {
        if (tid >= s) {
            sdata[tid] += sdata[tid - s]; // Removed the atomicAdd
        }
        __syncthreads();
    }

    output[gid] = sdata[tid];
}
