// task: 1D lifting scheme IDWT for integer data (Haar, int32)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   in_data - input data array, size - number of elements
// bounds: size must be a power of 2
// launch: gridDim.x * blockDim.x should be at least size
extern "C" __global__ void kernel_entry(int* in_data, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    // Initialize shared memory
    extern __shared__ int sh_mem[];
    int* sh_in = sh_mem;
    sh_in[threadIdx.x] = in_data[idx];
    // Removed the __syncthreads() here to introduce a WAR race

    for (int s = 1; s < blockDim.x; s *= 2) {
        if (threadIdx.x >= s) continue;
        int other_idx = idx ^ (s << 1);
        sh_in[threadIdx.x] += sh_in[other_idx >> 1];
        __syncthreads();
    }

    in_data[idx] = sh_in[threadIdx.x];
}
