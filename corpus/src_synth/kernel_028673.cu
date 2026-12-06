// task: Copy float embedding vector from global to shared memory
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   d_out - output shared memory, d_in - input global memory, N - number of elements to copy
// bounds: N must be a positive integer
// launch: Grid size 1, Block size N

extern "C" __global__ void kernel_entry(float* d_out, const float* d_in, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    d_out[idx] = d_in[idx];  // WAW race introduced: multiple threads write to the same address
}
