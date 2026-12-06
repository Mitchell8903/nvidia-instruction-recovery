// task: Optical flow: Lucas-Kanade (initial patch search) `float2` out-of-place
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* I,          // Input image data
    float* J,          // Reference image data
    float2* flow,      // Output optical flow field
    int width,         // Width of the images
    int height,        // Height of the images
    int patch_size     // Size of the search patch
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width - patch_size || y >= height - patch_size) return;

    float2 f;
    f.x = 0.0f;
    f.y = 0.0f;

    for (int i = -patch_size / 2; i <= patch_size / 2; ++i) {
        for (int j = -patch_size / 2; j <= patch_size / 2; ++j) {
            int idxI = y * width + x;
            int idxJ = (y + i) * width + (x + j);

            float Iij = I[idxI];
            float Jij = J[idxJ];

            f.x += Iij * Jij;
            f.y += Jij * Jij;
        }
    }

    flow[y * width + x + 1] = f; // Out-of-bounds write
}
