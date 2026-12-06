// task: Write compressed color data (e.g., RGBM) to global memory (uint).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   rgba_data: pointer to RGBA input data (char), dest: pointer to output data (unsigned int)
// bounds: rgba_data is grid-stride, dest is global; both are at least size [gridDim.x * blockDim.x]
// launch: dim3(gridDim.x, 1, 1)

__device__ unsigned int pack_rgba_to_rgbm(char* rgba) {
    float r = static_cast<float>(rgba[0]) / 255.0f;
    float g = static_cast<float>(rgba[1]) / 255.0f;
    float b = static_cast<float>(rgba[2]) / 255.0f;
    float m = fmax(fmax(r, g), b);

    unsigned int rgbm = (unsigned int)(r * 255) << 16 |
                         (unsigned int)(g * 255) << 8  |
                         (unsigned int)(b * 255);
    unsigned int m_bits = 0;
    if (m > 0.0f) {
        float log_m = log2f(m);
        m_bits = static_cast<unsigned int>(log_m * 8 + 128);
    }
    return rgbm | (m_bits << 24);
}

extern "C" __global__ void kernel_entry(char* rgba_data, unsigned int* dest) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(gridDim.x * blockDim.x)) return;

    unsigned int rgbm = pack_rgba_to_rgbm(rgba_data + idx * 4); // OOB read: rgba[4]
    dest[idx] = rgbm;
}
