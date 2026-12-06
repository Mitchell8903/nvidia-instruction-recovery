// task: Insert multiple `int8_t` network packets into a global buffer, using atomic index increment
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int8_t* packets, int packet_size, int8_t* buffer, long long buffer_size) {
    const long long global_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_id >= packet_size) return;

    const int8_t* packet = packets + global_id * packet_size;
    volatile int write_index = atomicAdd((int*)&buffer_size, 0);

    while (write_index + packet_size > buffer_size) {
        __syncthreads();
        write_index = atomicAdd((int*)&buffer_size, 0);
    }

    for (long long i = 0; i < packet_size; ++i) { // Change to read one past the end
        buffer[write_index + i] = packet[i];
        buffer[write_index + i + 1] = packet[i]; // Out-of-bounds read here
    }
}
