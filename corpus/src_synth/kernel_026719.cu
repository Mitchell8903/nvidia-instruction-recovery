// task: Generate dHash from 9x8 uint8_t image comparing diagonal (top-left vs bottom-right) neighbors
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   img: input 9x8 image, out: output hash value
// bounds: img is always 9x8
// launch: gridDim.x * blockDim.x >= 1 and gridDim.y * blockDim.y >= 1

extern "C" __global__ void kernel_entry(const unsigned char* img, unsigned char* out) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 8) {
        int hash = 0;
        for (int i = 0; i < 9; ++i) {
            if ((img[i * 9 + i] > img[(i+1) * 9 - i - 2]) ^ ((i & 1) == 0)) {
                hash |= 1 << (8 - i);
            }
        }
        out[idx] = hash; // Remove atomicOr and write directly to out
    }
}
