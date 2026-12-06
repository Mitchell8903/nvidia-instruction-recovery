// task: Perform a batched 1D median filter on sensor data (float, shared memory)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input_data - pointer to input array of floats
//        output_data - pointer to output array of floats
//        num_samples - number of samples in each batch
// bounds: num_samples >= 3
// launch: grid-stride loop; block size should be odd and at least 3

__device__ float median(float a, float b, float c) {
    if (a < b) {
        return (b < c) ? b : ((a < c) ? c : a);
    } else {
        return (a < c) ? a : ((b < c) ? c : b);
    }
}

extern "C" __global__ void kernel_entry(float* input_data, float* output_data, int num_samples) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_samples) return;

    // Shared memory for median calculation
    __shared__ float shared_mem[3];
    int offset = (blockIdx.y * blockDim.y + threadIdx.y) * num_samples;

    // Load data into shared memory
    shared_mem[threadIdx.x] = input_data[offset + idx];
    __syncthreads();

    // Perform median calculation using shared memory
    if (threadIdx.x == 0) {
        float val = shared_mem[1]; // oob_write: should be shared_mem[2]
        if (num_samples > 3) {
            val = median(shared_mem[0], shared_mem[1], shared_mem[2]);
        }
        output_data[offset + idx] = val;
    }
}
