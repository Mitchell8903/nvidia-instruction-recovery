// task: SART backprojection, float, with beam hardening correction application
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   src: input volume data, dst: output reconstruction data, weights: beam hardening weights, depth: number of slices, width: slice width, height: slice height
// bounds: 0 <= x < width, 0 <= y < height, 0 <= z < depth
// launch: (depth + 255) / 256, (width * height + 255) / 256, 1

extern "C" __global__ void kernel_entry(float* src, float* dst, float* weights, int depth, int width, int height) {
    const int z = blockIdx.x * blockDim.x + threadIdx.x;
    if (z >= depth) return;

    const int idx = z * width * height;
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const int src_idx = idx + y * width + x;
            if (src[src_idx] == 0.0f) continue;

            float sum = 0.0f, weight_sum = 0.0f;
            for (int dz = -1; dz <= 2; ++dz) { // oob write here
                const int nz = z + dz;
                if (nz < 0 || nz >= depth) continue;

                const int nidx = nz * width * height + y * width + x;
                const float w = weights[nz];
                sum += src[nidx] * w;
                weight_sum += w;
            }

            dst[src_idx] = sum / (weight_sum == 0.0f ? 1.0f : weight_sum);
        }
    }
}
