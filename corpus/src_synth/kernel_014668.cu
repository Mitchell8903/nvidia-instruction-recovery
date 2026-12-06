// task: Generate normal float numbers (Ziggurat method) using texture memory for table lookups.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   seed: initial seed for random number generation, table: pointer to Ziggurat table in device memory, threshold: threshold value from Ziggurat table, result: output array for random numbers
// bounds: seed >= 0, table != NULL, threshold > 0, result != NULL, size > 0
// launch: grid stride loop; threads per block = 256; blocks per grid >= (size + 255) / 256

extern "C" __global__ void kernel_entry(int seed, float* table, float threshold, float* result, int size) {
    __shared__ float s_table[10];
    __syncthreads();

    // Load the first 10 elements of the table into shared memory
    if (threadIdx.x < 10) {
        s_table[threadIdx.x] = table[threadIdx.x];
    }
    __syncthreads();

    int index = blockIdx.x * blockDim.x + threadIdx.x;
    while (index < size) {
        float x = seed / 256.0f;
        seed = seed * 1103515245 + 12345;
        if (x < threshold) {
            int k = (int)(x * s_table[9]);
            if (k == 0) {
                x = s_table[0] - x;
            } else {
                while (x > s_table[k]) {
                    k--;
                }
                float u = seed / 256.0f;
                seed = seed * 1103515245 + 12345;
                x = s_table[k] - (s_table[k + 1] - s_table[k]) * u;
            }
        } else {
            x = sqrt(-2.0f * log(1.0f - x));
        }
        __syncthreads(); // Barrier inside branch based on threadIdx.x
        if (threadIdx.x % 2 == 0) {
            result[index] = x;
        }
        index += blockDim.x * gridDim.x;
    }
}
