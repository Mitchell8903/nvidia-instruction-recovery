// task: Convert int32 column to bool array based on even/odd.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: pointer to input int32 array, output: pointer to output bool array, size: number of elements in the arrays
// bounds: size > 0
// launch: grid-stride loop

extern "C" __global__ void kernel_entry(int* input, bool* output, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= size) return;

    // WAW data race vulnerability introduced here
    output[0] = (input[idx] % 2 == 0);  // Removed conditional guard and made unconditional write to the same address
}
