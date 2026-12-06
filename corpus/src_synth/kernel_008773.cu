// task: Composite two RGB images (float, simple overlay with mask)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   img1: input image 1, img2: input image 2, mask: input mask, output: output image
// bounds: img1 and img2 have the same dimensions (w, h), mask has the same dimensions as img1 and img2, output has the same dimensions as img1 and img2
// launch: <gridSize>(ceil(w/256), ceil(h/256)) with block size (256, 256)

extern "C" __global__ void kernel_entry(float* img1, float* img2, float* mask, float* output, int w, int h) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < w && y < h) {
        const int idx1 = (y * w + x) * 3;
        const int idx2 = idx1;
        const int idxMask = idx1;
        const int idxOut = idx1;

        const float m = mask[idxMask];
        if (threadIdx.x % 2 == 0) {
            __syncthreads();
        }
        output[idxOut] = img1[idx1] * (1.0f - m) + img2[idx2] * m;
    }
}
