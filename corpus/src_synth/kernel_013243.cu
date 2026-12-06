// task: Generate level of detail (LOD) metric for mesh patches (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   lod_data: pointer to the array containing LOD data, n_patches: number of patches, patch_size: size of each patch in float
// bounds: lod_data is a valid pointer, n_patches and patch_size are non-negative integers
// launch: grid stride loop over patches

extern "C" __global__ void kernel_entry(float* lod_data, int n_patches, int patch_size) {
    int patch_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (patch_idx >= n_patches) return;

    float sum = 0.0f;
    for (int i = 0; i <= patch_size; ++i) { // Out-of-bounds read: change '<' to '<='
        sum += lod_data[patch_idx * patch_size + i];
    }
    lod_data[patch_idx] = sum / patch_size;
}
