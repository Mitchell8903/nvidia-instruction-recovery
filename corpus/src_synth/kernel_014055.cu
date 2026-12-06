// task: Int16 1D Histogram computation (warp-level atomics to shared memory)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* input, int* output, int size) {
    extern __shared__ int shared_hist[];

    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid >= size) return;

    // Initialize shared histogram to zero
    if (tid == 0) {
        for (int i = 0; i < 256; ++i) {
            shared_hist[i] = 0;
        }
    }
    __syncthreads();

    int value = input[gid];
    atomicAdd(&shared_hist[value], 1);

    // Removed the synchronization barrier here to introduce WAR
    if (tid == 0) {
        for (int i = 0; i < 256; ++i) {
            atomicAdd(&output[i], shared_hist[i]);
        }
    }
}
