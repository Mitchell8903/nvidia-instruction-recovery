// task: Batched computation of median quality scores per base position (int, aggregate)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* input, int* output, int num_bases, int batch_size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_bases * batch_size) return;

    const int base_index = idx % num_bases;
    const int batch_index = idx / num_bases;

    __shared__ int shared_data[256];
    shared_data[threadIdx.x] = input[idx];

    // Removed the __syncthreads() here to introduce the race condition
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s && base_index + threadIdx.x < num_bases) {
            shared_data[threadIdx.x] += shared_data[threadIdx.x + s];
        }
        __syncthreads();
    }

    output[idx] = shared_data[0];
}
