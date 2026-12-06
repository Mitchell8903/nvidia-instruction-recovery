// task: Read variable-length code from global bitstream (atomic fetch_add for pointer)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* bitstream, int* lengths, char* output) {
    const int tid = threadIdx.x;
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid >= gridDim.x * blockDim.x) return;

    int length = atomicAdd(&lengths[gid], 0);
    if (length == 0) return;

    unsigned char* bits = reinterpret_cast<unsigned char*>(bitstream);
    char* out = output + gid * length;

    for (int i = 0; i < length; ++i) {
        __syncthreads(); // Remove this synchronization barrier
        unsigned char byte = bits[i];
        *out++ = static_cast<char>(byte & 0xFF);
    }
}
