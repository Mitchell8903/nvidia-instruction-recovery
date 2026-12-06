// task: General: Reduce a vector of float values to a single sum
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: pointer to input vector of floats, length: number of elements in the vector
// bounds: length > 0
// launch: grid size * block size >= length

extern "C" __global__ void kernel_entry(float* input, float* output, int length) {
    extern __shared__ float sdata[];

    // load data into shared memory
    unsigned int tid = threadIdx.x;
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < length) {
        sdata[tid] = input[i];
    } else {
        sdata[tid] = 0.0f; // pad with zeros if there are fewer elements than block size
    }
    // __syncthreads(); // Removed synchronization barrier

    // reduce in shared memory
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        // __syncthreads(); // Removed synchronization barrier
    }

    // write result for this block to global memory
    if (tid == 0) {
        output[blockIdx.x] = sdata[0];
    }
}
