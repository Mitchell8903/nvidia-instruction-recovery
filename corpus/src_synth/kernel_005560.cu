// task: AES-128 GCM encrypt N blocks (high-throughput, batched operations)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* in, char* out, int n) {
    // args:   in - input data buffer, out - output data buffer, n - number of blocks
    // bounds: in and out must be aligned to 16 bytes, n must be a positive integer
    // launch: any grid/block size is valid

    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    // Bounds check for input and output buffers
    if (i * 16 < 0 || i * 16 >= n * 16) return;

    // Example: Copy data from input to output (placeholder)
    for (int j = 0; j < 16; ++j) {
        out[i * 16 + j] = in[i * 16 + j];
    }
}
