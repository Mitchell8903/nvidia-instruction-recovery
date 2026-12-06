// task: Calculate precursor m/z values from `int` encoded raw data (int to float conversion)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   raw_data: input array of encoded m/z values, output_buffer: buffer for decoded m/z values
// bounds: raw_data size is multiples of 4, output_buffer size matches raw_data
// launch: gridDim.x * blockDim.x = number of elements in raw_data

__device__ float decode_mz(int encoded) {
    // Implement the decoding logic here
    return (float)(encoded & 0xFFFFF) / (float)((encoded >> 20) | 1);
}

extern "C" __global__ void kernel_entry(const int* raw_data, float* output_buffer, int size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        // Remove the guard that serializes writes from multiple threads to one slot
        output_buffer[idx] = decode_mz(raw_data[idx]);
    }
}
