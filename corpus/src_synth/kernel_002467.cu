// task: Perform bit-reversal permutation for float2 data in-place
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input_data - pointer to float2 array
// bounds: input_data points to a valid array of length N, where N is a power of 2
// launch: grid stride loop with block size equal to half the array size

__device__ __forceinline__ unsigned int bit_reverse(unsigned int x) {
    x = (x & 0x55555555u) << 1 | (x & 0xaaaaaaaau) >> 1;
    x = (x & 0x33333333u) << 2 | (x & 0xccccccccu) >> 2;
    x = (x & 0x0f0f0f0fu) << 4 | (x & 0xf0f0f0f0u) >> 4;
    x = (x & 0x00ff00ffu) << 8 | (x & 0xff00ff00u) >> 8;
    return x << 16 | x >> 16;
}

extern "C" __global__ void kernel_entry(float2* input_data, int N) {
    unsigned int tid = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int idx = bit_reverse(tid);

    if (idx < N / 2) {
        float2 temp = input_data[tid];
        input_data[tid] = input_data[idx + N / 2]; // Race condition here
        __syncthreads(); // Added sync to fix race, remove this line to introduce race
        input_data[idx + N / 2] = temp;
    }
}
