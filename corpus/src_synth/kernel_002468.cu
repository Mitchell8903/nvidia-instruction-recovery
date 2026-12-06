// task: Perform bit-reversal permutation for double2 data out-of-place
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: input double2 array, output: output double2 array, N: number of elements
// bounds: input and output arrays must be at least N elements long
// launch: grid-stride loop with blockIdx.x and threadIdx.x

extern "C" __global__ void kernel_entry(double2 *input, double2 *output, int N) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= N) return;

    int reverse = 0;
    for (int i = 31; i >= 0; --i) {
        reverse <<= 1;
        reverse |= (tid >> i) & 1;
    }

    __syncthreads(); // Remove this to introduce the race
    output[reverse] = input[tid];
}
