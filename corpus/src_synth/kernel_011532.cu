// task: Reduction to find approximate 75th percentile of 1D float array
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: Input array of floats; n: Number of elements; output: Output array for results
// bounds: input size is at least 1, output size is at least 1
// launch: Grid-stride loop with dynamic shared memory

extern "C" __global__ void kernel_entry(float *input, int n, float *output) {
    extern __shared__ float s_data[];

    int tid = threadIdx.x;
    int id = blockIdx.x * blockDim.x + threadIdx.x;

    if (id >= n) return;

    s_data[tid] = input[id];
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            s_data[tid] = fmaxf(s_data[tid], s_data[tid + s]); // Removed atomicAdd
        }
        __syncthreads();
    }

    if (tid == 0) output[blockIdx.x] = s_data[0];
}
