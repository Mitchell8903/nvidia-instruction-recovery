// task: Combine diffuse and specular materials with a blend factor (float).
// injection_type: safe

#include <cuda_runtime.h>

// args:   diffuse: char*, size_t diff_size, specular: char*, size_t spec_size, output: char*, float blend_factor
// bounds: diff_size > 0 && spec_size > 0 && diff_size == spec_size
// launch: (diff_size + 255) / 256, 1, 1

__device__ void blendMaterials(char* diffuse, size_t diff_size, char* specular, float blend_factor, char* output) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < diff_size) {
        char diff_pixel = diffuse[idx];
        char spec_pixel = specular[idx];
        char blended_pixel = static_cast<char>(diff_pixel * (1.0f - blend_factor) + spec_pixel * blend_factor);
        output[idx] = blended_pixel;
    }
}

extern "C" __global__ void kernel_entry(char* diffuse, size_t diff_size, char* specular, float blend_factor, char* output) {
    blendMaterials(diffuse, diff_size, specular, blend_factor, output);
}
