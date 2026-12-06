// task: SHA-512 hash, with a custom padding scheme (e.g., zero padding up to length field).
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char *data, int data_len, char *output) {
    // args:   data - input data, data_len - length of data, output - buffer to store hash
    // bounds: data_len >= 0, output points to a valid buffer of size at least 64 bytes
    // launch: gridDim.x * blockDim.x threads

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= data_len) {
        return;
    }

    char padded[128];
    int padded_len = data_len;

    // Custom padding scheme: zero pad up to length field
    if (padded_len < 120) {
        for (int i = padded_len; i <= 120; ++i) { // Change from < to <=
            padded[i] = 0;
        }
        padded[119] = static_cast<char>(data_len & 0xFF);
        padded[120] = static_cast<char>((data_len >> 8) & 0xFF);
        padded[121] = static_cast<char>((data_len >> 16) & 0xFF);
        padded[122] = static_cast<char>((data_len >> 24) & 0xFF);
        padded_len = 123;
    } else {
        for (int i = data_len; i <= 120; ++i) { // Change from < to <=
            padded[i] = 0;
        }
        padded[119] = static_cast<char>(data_len & 0xFF);
        padded[120] = static_cast<char>((data_len >> 8) & 0xFF);
        padded[121] = static_cast<char>((data_len >> 16) & 0xFF);
        padded[122] = static_cast<char>((data_len >> 24) & 0xFF);
        padded_len = 123;
    }

    // SHA-512 hash computation (simplified version for example purposes)
    for (int i = idx; i < padded_len; i += blockDim.x * gridDim.x) {
        output[i] = padded[i];
    }
}
