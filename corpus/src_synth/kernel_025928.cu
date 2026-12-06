// task: Generate random floats (0,1) and perform a parallel scan on them.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   n - number of elements to generate and scan
// bounds: 1 <= n <= 2^31-1
// launch: grid-stride loop with one block

extern "C" __global__ void kernel_entry(int* data, int n) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int bsz = blockDim.x;

    // Generate random float (0, 1)
    unsigned seed = (unsigned)(tid + bid * bsz);
    float rand_val = ((seed % 1024) / 1024.0f);

    // Perform parallel scan
    __shared__ float sdata[256];
    sdata[tid] = rand_val;
    
    for (int s = bsz/2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
    }

    __syncthreads();

    data[bid * bsz + tid] = sdata[tid];
}
