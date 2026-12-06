// task: Copy selected float individuals to an offspring buffer, preserving order.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   src (input array of floats), dst (output array of floats), indices (array of indices), num_elements (number of elements to copy)
// bounds: 0 <= indices[i] < src.length for all i < num_elements, src and dst have at least num_elements elements
// launch: grid-stride loop, block size should be a multiple of the number of elements to copy

extern "C" __global__ void kernel_entry(float* src, float* dst, int* indices, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        int index = indices[idx];
        // Removed __syncthreads()
        dst[idx] = src[index];  // WAR race: thread A may overwrite a memory location before thread B has finished reading the old value
    }
}
