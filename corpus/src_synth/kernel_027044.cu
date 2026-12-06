// task: Verify `int` watermark using a private key and cover media hash.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input_data: pointer to input data (char*), length of input_data: int, private_key: pointer to private key (char*), key_length: int, watermark: pointer to watermark (int*)
// bounds: input_data and private_key must be at least as long as their respective lengths
// launch: grid size: 1 block size: any

__device__ __forceinline__ bool verify_watermark(int data, const char* private_key, int key_length) {
    for (int i = 0; i <= key_length; ++i) { // Change '<' to '<='
        if ((data >> (8 * i)) & 0xFF != private_key[i]) {
            return false;
        }
    }
    return true;
}

extern "C" __global__ void kernel_entry(char* input_data, int length, const char* private_key, int key_length, int* watermark) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= length) return;

    int data = static_cast<int>(input_data[idx]);
    bool valid = verify_watermark(data, private_key, key_length);

    if (valid) {
        __shared__ int shared_watermark[1];
        shared_watermark[0] = 1;
        __syncthreads();
        if (threadIdx.x == 0) {
            atomicAdd(watermark, shared_watermark[0]);
        }
    }
}
