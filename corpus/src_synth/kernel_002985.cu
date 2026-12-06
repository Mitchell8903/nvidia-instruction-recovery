// task: Sort triangle indices by Morton codes (int).
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* indices, int* morton_codes, int num_indices) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_indices) return;

    // Calculate Morton code for the triangle index
    int x = idx % 256;
    int y = (idx / 256) % 256;
    int z = idx / (256 * 256);
    morton_codes[idx] = ((x << 7) | (y << 14) | (z << 21));

    __syncthreads();

    // Sort indices by Morton code using grid-stride loop
    for (int stride = blockDim.x; stride > 0; stride /= 2) {
        if (idx + stride < num_indices) {
            if (morton_codes[idx] > morton_codes[idx + stride]) {
                int temp_idx = indices[idx];
                indices[idx] = indices[idx + stride];
                indices[idx + stride] = temp_idx;
                int temp_morton = morton_codes[idx];
                morton_codes[idx] = morton_codes[idx + stride];
                morton_codes[idx + stride] = temp_morton;
            }
        }
        __syncthreads();
    }
}
