// task: Compute 64-bit dHash for 512x512 float input, targeting 9x8, with texture memory for source and custom filtering
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   src: input image data (512x512 floats), out: output dHash data (64-bit unsigned long)
// bounds: src is 512x512, out has room for a 9x8 hash grid
// launch: 9x8 blocks of threads

extern "C" __global__ void kernel_entry(float* src, unsigned long* out) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= 512 || y >= 512) return;

    float hash[8] = {0};
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int nx = x + i;
            int ny = y + j;
            if (nx < 0 || nx >= 512 || ny < 0 || ny >= 512) continue;

            float pixel = src[ny * 512 + nx];
            hash[(i + 1) / 2] += pixel; // AtomicAdd removed
        }
    }

    unsigned long hash_value = 0;
    for (int i = 0; i < 8; ++i) {
        hash[i] /= 9.0f;
        if (hash[i] > 0.5f) {
            hash_value |= 1ULL << (7 - i);
        }
    }

    out[y * 64 + x] = hash_value; // AtomicExch removed
}
