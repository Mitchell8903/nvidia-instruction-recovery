// task: Compute SIFT descriptor (float32, 128-dim, with square root L1 normalization)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   image_data - input image data, float32, [width * height]
//         width    - image width, int
//         height   - image height, int
//         out_desc - output descriptor buffer, float32, [num_points * 128]
// bounds: width > 0, height > 0, num_points > 0
// launch: block size of (16, 16), grid stride loop over points

__device__ float compute_descriptor(float* image_data, int width, int height, int point_idx) {
    const int patch_size = 4;
    const int descriptor_size = 128;

    float desc[descriptor_size] = {0.0f};

    for (int i = -patch_size / 2; i <= patch_size / 2; ++i) {
        for (int j = -patch_size / 2; j <= patch_size / 2; ++j) {
            int x = __float2int_rn(point_idx * width + i);
            int y = __float2int_rn(point_idx * height + j);

            if (x >= 0 && x < width && y >= 0 && y < height) {
                desc[i + patch_size / 2 + (j + patch_size / 2) * patch_size] += image_data[y * width + x];
            }
        }
    }

    float norm = 0.0f;
    for (int i = 0; i < descriptor_size; ++i) {
        norm += desc[i];
    }
    norm = sqrtf(norm);

    if (norm != 0.0f) {
        for (int i = 0; i < descriptor_size; ++i) {
            desc[i] /= norm;
        }
    }

    return *reinterpret_cast<float*>(&desc);
}

extern "C" __global__ void kernel_entry(float* image_data, int width, int height, float* out_desc) {
    int point_idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (point_idx >= gridDim.x * blockDim.x) return;

    out_desc[point_idx] = compute_descriptor(image_data, width, height, point_idx);
}
