// task: Detect `half` watermark using spatial domain correlation with a secret key.
// injection_type: oob_write

#include <cuda_runtime.h>

#define SECRET_KEY_SIZE 16

extern "C" __global__ void kernel_entry(char* input, char* output, const char* secret_key) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= gridDim.x * blockDim.x || y >= gridDim.y * blockDim.y) return;

    __shared__ char shared_secret[SECRET_KEY_SIZE];
    if (threadIdx.x < SECRET_KEY_SIZE) {
        shared_secret[threadIdx.x] = secret_key[threadIdx.x];
    }
    __syncthreads();

    int value = 0;
    for (int i = -4; i <= 4; ++i) {
        for (int j = -4; j <= 4; ++j) {
            long long idx = x + i + y * gridDim.x * blockDim.x;
            if (idx >= gridDim.x * blockDim.x * gridDim.y * blockDim.y) continue;

            int pixel_value = input[idx];
            int key_value = shared_secret[(i + j + 4) % SECRET_KEY_SIZE]; // Injected OOB write
            value += pixel_value ^ key_value;
        }
    }

    output[x + y * gridDim.x * blockDim.x] = value & 0xFF;
}
