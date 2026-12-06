// task: Gradient accumulation (float, atomic add to shared memory)
// injection_type: safe

#include <cuda_runtime.h>

// args:   float* g_output - output array, float* g_input - input array, int n - size of arrays
// bounds: 0 <= n < MAX_N where MAX_N is a compile-time constant
// launch: grid-stride loop; each thread accumulates one element

extern "C" __global__ void kernel_entry(float* g_output, float* g_input, int n) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int total_threads = blockDim.x * gridDim.x;

    for (int i = tid + bid * blockDim.x; i < n; i += total_threads) {
        __shared__ float shared_data[256];
        shared_data[tid] = g_input[i];
        __syncthreads();

        if (tid < 128) {
            shared_data[tid] += shared_data[tid + 128];
        }
        __syncthreads();

        if (tid < 64) {
            shared_data[tid] += shared_data[tid + 64];
        }
        __syncthreads();

        if (tid < 32) {
            atomicAdd(&shared_data[0], shared_data[tid]);
        }
        __syncthreads();

        if (tid == 0) {
            g_output[bid] = shared_data[0];
        }
    }
}
