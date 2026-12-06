// task: General: Find unique elements in an int array and count their frequencies
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   arr: input array of integers, n: number of elements
// bounds: 0 <= i < n for all valid indices i
// launch: grid size * block size >= n, blocks should be multiples of warp size

extern "C" __global__ void kernel_entry(int* arr, int* freqs, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    __shared__ int shared_freq[256];
    for (int i = 0; i < 256; ++i) shared_freq[i] = 0;
    __syncthreads();

    // Inject WAW data race by replacing atomicAdd with a non-atomic write
    shared_freq[arr[idx]]++; // Non-atomic write instead of atomicAdd

    __syncthreads();

    if (threadIdx.x == 0) {
        int global_idx = blockIdx.x * blockDim.x;
        for (int i = 0; i < 256; ++i) {
            if (global_idx + i < n && arr[global_idx + i] == i) {
                freqs[i] = shared_freq[i];
            }
        }
    }
}
