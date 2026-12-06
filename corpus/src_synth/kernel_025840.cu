// task: Generate N random permutations of indices (ints) per thread block.
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* output, int* indices, int count, int num_perms) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int bdimx = blockDim.x;

    for (int p = 0; p < num_perms; ++p) {
        // Generate a random permutation index
        unsigned int seed = (bid * bdimx + tid) * 17 + p;
        for (int i = count - 1; i > 0; --i) {
            int j = __mul24(seed, i) >> 31;
            seed ^= j;
            int temp = indices[j];
            indices[j] = indices[i];
            indices[i] = temp;
        }

        // Copy the permutation to output
        for (int i = 0; i < count; ++i) {
            output[(bid * bdimx + tid) * num_perms + p * count + i] = indices[i]; // Remove __syncthreads()
        }
    }
}
