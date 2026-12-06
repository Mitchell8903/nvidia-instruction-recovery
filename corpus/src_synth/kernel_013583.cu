// task: OSEM backprojection, float, atomic accumulation, subset-based
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* output, const float* input, long long num_elements, int subset_size) {
    // args:   output - output array, input - input array, num_elements - total number of elements in input and output arrays, subset_size - size of the subset
    // bounds: num_elements > 0, subset_size > 0, subset_size <= num_elements
    // launch: grid stride loop, block size should be at least subset_size

    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= num_elements) {
        return;
    }

    float value = __ldca(&input[index]);
    output[index] = value;  // Removed atomicAdd and replaced with a non-atomic write
}
