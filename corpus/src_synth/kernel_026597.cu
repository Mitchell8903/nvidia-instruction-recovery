// task: Compute 8x8 average hash for a batch of 128x128 float images
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   img (input 128x128 float images), out (output 8x8 char hashes)
// bounds: img width is 128, height is 128, batch size is multiple of 32
// launch: grid.x = ceil(batch_size / 32), block.x = 32

extern "C" __global__ void kernel_entry(float* __restrict__ img, char* __restrict__ out) {
    const int batch_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (batch_idx >= gridDim.x * blockDim.x) return;

    float sum = 0.0f;
    for (int y = 0; y < 128; y++) {
        for (int x = 0; x < 128; x++) {
            const int idx = batch_idx * 128 * 128 + y * 128 + x;
            sum += img[idx];
        }
    }

    const float avg = sum / (128.0f * 128.0f);
    char hash = avg > 0.5f ? 1 : 0;

    out[batch_idx + 1] = hash; // Out-of-bounds write
}
