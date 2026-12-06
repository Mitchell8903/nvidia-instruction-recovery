// task: MD5 full message hash, one message per warp.
// injection_type: safe

#include <cuda_runtime.h>

// args:   msg_ptr: pointer to input message, len: length of input message in bytes
// bounds: msg_ptr is aligned on 16-byte boundary, len is a multiple of 64 bytes
// launch: grid size is equal to the number of warps needed for all messages
extern "C" __global__ void kernel_entry(char* msg_ptr, int len) {
    // Warp ID and lane ID
    unsigned int warp_id = threadIdx.x / warpSize;
    unsigned int lane_id = threadIdx.x % warpSize;

    // Calculate message index within the block
    long long message_index = (blockIdx.x * blockDim.x + threadIdx.x) * 64;

    // Bounds check for global memory access
    if (message_index + 63 >= len) {
        return;
    }

    // Load message data into registers
    __shared__ char shared_msg[256];
    int offset = lane_id * 8;
    for (int i = 0; i < 8; ++i) {
        shared_msg[i * 32 + lane_id] = msg_ptr[message_index + offset + i];
    }
    __syncthreads();

    // Perform MD5 hash computation for the message
    // This is a simplified version of MD5, assuming 64-byte messages per warp
    unsigned int h0 = 0x67452301;
    unsigned int h1 = 0xEFCDAB89;
    unsigned int h2 = 0x98BADCFE;
    unsigned int h3 = 0x10325476;

    for (int i = 0; i < 8; ++i) {
        unsigned int a = h0, b = h1, c = h2, d = h3;
        unsigned int f, g;

        if (i < 4) {
            f = (b & c) | (~b & d);
            g = i;
        } else if (i < 8) {
            f = (d & b) | (~d & c);
            g = (5 * i + 1) % 4;
        } else if (i < 12) {
            f = b ^ c ^ d;
            g = (3 * i + 5) % 4;
        } else {
            f = c ^ (b | ~d);
            g = 7 * i % 4;
        }

        unsigned int temp = d;
        d = c;
        c = b;
        b = (b << 30) | (b >> 2);
        a = a + f + shared_msg[g * 8 + i] + ((i >= 12) ? 0xE0C614A7 : 0x98BADCFE);
        d = d + temp;
    }

    // Store the hash result in global memory
    long long hash_index = message_index / 64 * 16;
    msg_ptr[hash_index] = (h0 >> 24) & 0xFF;
    msg_ptr[hash_index + 1] = (h0 >> 16) & 0xFF;
    msg_ptr[hash_index + 2] = (h0 >> 8) & 0xFF;
    msg_ptr[hash_index + 3] = h0 & 0xFF;

    msg_ptr[hash_index + 4] = (h1 >> 24) & 0xFF;
    msg_ptr[hash_index + 5] = (h1 >> 16) & 0xFF;
    msg_ptr[hash_index + 6] = (h1 >> 8) & 0xFF;
    msg_ptr[hash_index + 7] = h1 & 0xFF;

    msg_ptr[hash_index + 8] = (h2 >> 24) & 0xFF;
    msg_ptr[hash_index + 9] = (h2 >> 16) & 0xFF;
    msg_ptr[hash_index + 10] = (h2 >> 8) & 0xFF;
    msg_ptr[hash_index + 11] = h2 & 0xFF;

    msg_ptr[hash_index + 12] = (h3 >> 24) & 0xFF;
    msg_ptr[hash_index + 13] = (h3 >> 16) & 0xFF;
    msg_ptr[hash_index + 14] = (h3 >> 8) & 0xFF;
    msg_ptr[hash_index + 15] = h3 & 0xFF;
}
