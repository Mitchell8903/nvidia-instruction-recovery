// task: Search `int` array for first element that is part of a 3-element arithmetic progression
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   in - input int array; N - number of elements; out - output index (or -1 if not found)
// bounds: N > 0
// launch: grid-stride loop, single block

extern "C" __global__ void kernel_entry(int* in, int N, int* out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Grid-stride loop to handle varying grid and block sizes
    for (int i = idx; i <= N - 2; i += blockDim.x * gridDim.x) { // Change to i <= N - 2
        if (i >= N - 2) break;

        int a = in[i];
        int b = in[i + 1];
        int c = in[i + 2];

        if (b - a == c - b) {
            *out = i;
            return;
        }
    }

    // No progression found
    *out = -1;
}
