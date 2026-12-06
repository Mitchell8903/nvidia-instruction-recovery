// task: Hash table (int key, int val) with values that are simple structs (int2, float2, etc.)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   keys (input), vals (output), size (size of the input arrays)
// bounds: keys and vals must be at least 'size' elements long
// launch: 1 block with size threads, where size is a multiple of 32

extern "C" __global__ void kernel_entry(int* keys, int2* vals, int size) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    const int stride = blockDim.x * gridDim.x;

    for (int i = tid; i < size; i += stride) {
        // Example hash function: simple modulo
        int index = keys[i] % size;
        if (index >= 0 && index < size) {
            vals[index].x = i;  // Remove __syncthreads() here
            vals[index].y = static_cast<float>(i);
        }
    }
}
