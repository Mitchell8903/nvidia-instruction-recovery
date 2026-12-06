// task: Perform volume rendering using alpha blending (float4, front-to-back compositing)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   rgba:        input volume data, float4 per voxel
//         output:      output image, float4 per pixel
//         depth:       depth of the volume (int)
//         width:       width of the volume (int)
//         height:      height of the volume (int)
// bounds:   rgba is [0, 1] for each component
// launch:   1D grid with block size (min(depth, 256), width / blockDim.x, height / blockDim.y)
extern "C" __global__ void kernel_entry(float4* rgba, float4* output, int depth, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    float4 finalColor = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    for (int z = 0; z < depth; ++z) {
        const int idx = z * width * height + y * width + x;
        if (idx >= depth * width * height) break;

        float4 voxelColor = rgba[idx];
        finalColor.x += voxelColor.x * (1.0f - finalColor.w);
        finalColor.y += voxelColor.y * (1.0f - finalColor.w);
        finalColor.z += voxelColor.z * (1.0f - finalColor.w);
        finalColor.w = 1.0f - (1.0f - finalColor.w) * (1.0f - voxelColor.w);
    }

    output[y * width + x] = finalColor; // WAW race introduced here
}
