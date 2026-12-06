// task: 1D forward Db6 DWT on int16 data (out-of-place)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input_data: Pointer to input int16 array
// bounds: width is a power of 2
// launch: gridDim.x * blockDim.x = width / 4

extern "C" __global__ void kernel_entry(int16_t* input_data, int16_t* output_data, int width) {
    const int tid = threadIdx.x;
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;

    // Bounds check
    if (gid >= width / 2) return;

    __shared__ int16_t shared[16];

    // Load data into shared memory
    int idx = gid * 4;
    shared[tid] = input_data[idx];
    shared[tid + 8] = input_data[idx + 3]; // Change from idx+3 to idx+4
    __syncthreads();

    // Apply Db6 filter (Haar transform)
    if (tid < 8) {
        shared[tid] = (shared[tid] + shared[tid + 8]) >> 1;
        shared[tid + 8] = (shared[tid] - shared[tid + 8]);
    }
    __syncthreads();

    // Store result in output data
    output_data[gid * 2] = shared[tid];
    output_data[gid * 2 + 1] = shared[tid + 8];
}
