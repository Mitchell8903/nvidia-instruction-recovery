// task: URL encode a char array string.
// injection_type: safe

#include <cuda_runtime.h>

static __device__ char url_encode_char(char c) {
    if ((c >= '0' && c <= '9') || (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z')) {
        return c;
    } else if (c == '-' || c == '_' || c == '.' || c == '~') {
        return c;
    } else {
        unsigned char uc = static_cast<unsigned char>(c);
        char hex[4] = {'%', '0', '0', '0'};
        hex[1] = "0123456789ABCDEF"[uc >> 4];
        hex[2] = "0123456789ABCDEF"[uc & 0xF];
        return *hex;
    }
}

extern "C" __global__ void kernel_entry(char* input, char* output, int length) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < length) {
        output[idx] = url_encode_char(input[idx]);
    }
}
