// task: Compute 64-bit pHash for 1920x1080 uint8_t image, using half-precision arithmetic for all steps
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ unsigned long long hash(unsigned short* data, int width, int height) {
    const int block_width = 16;
    const int block_height = 8;
    __shared__ unsigned short shared_data[block_width * block_height];

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        shared_data[threadIdx.y * block_width + threadIdx.x] = data[y * width + x];
    } else {
        shared_data[threadIdx.y * block_width + threadIdx.x] = 0;
    }
    __syncthreads();

    unsigned short avg = 0;
    for (int i = 0; i < block_height; ++i) {
        for (int j = 0; j <= block_width; ++j) { // Shift read index by +1
            avg += shared_data[i * block_width + j];
        }
    }
    avg /= (block_height * block_width);

    unsigned short hash_value = 0;
    for (int i = 0; i < block_height; ++i) {
        for (int j = 0; j < block_width; ++j) {
            if (shared_data[i * block_width + j] > avg) {
                hash_value |= (1 << ((i * block_width + j) & 63));
            }
        }
    }

    return hash_value;
}

extern "C" __global__ void kernel_entry(unsigned char* input, unsigned long long* output) {
    const int width = 1920;
    const int height = 1080;
    unsigned short* data = (unsigned short*)input;

    unsigned long long result = hash(data, width, height);

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 64) {
        output[idx] = result & ((1ULL << idx) - 1);
    }
}
