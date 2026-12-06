// task: Search `float` array for first element that matches a CRC checksum for its neighbors
// injection_type: raw_data_race

#include <cuda_runtime.h>
// args:   input_data - float pointer to input data
// bounds: input_size is positive
// launch: grid stride loop, shared memory not used, no dynamic allocation
extern "C" __global__ void kernel_entry(float* input_data, int input_size) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index > 0 && index < input_size - 1) {
        float current = input_data[index];
        // Simulate race by removing the syncthreads
        __threadfence();  // replaced with nothing to allow race
        float left = input_data[index - 1];
        float right = input_data[index + 1];
        unsigned int crc = (unsigned int)left ^ (unsigned int)current ^ (unsigned int)right;
        if (crc == 0x12345678) {
            // Found match, could write to global memory or use atomic operations here
        }
    }
}
