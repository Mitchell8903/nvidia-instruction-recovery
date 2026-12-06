// task: Perform a batched convolution for multi-agent observation fusion (half, shared memory)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   obs[batch][height][width], kernel[filter_height][filter_width], out[batch][out_height][out_width]
// bounds: obs and kernel are non-empty, out is large enough to hold the result
// launch: gridDim.x = (out_height + blockDim.y - 1) / blockDim.y, gridDim.y = (out_width + blockDim.x - 1) / blockDim.x, blockDim.x * blockDim.y <= 256

extern "C" __global__ void kernel_entry(const float* obs, const float* kernel, float* out, int batch, int height, int width, int filter_height, int filter_width, int out_height, int out_width) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < out_width && idy < out_height) {
        int batch_idx = blockIdx.z;
        float result = 0.0f;

        for (int f = 0; f <= filter_height; ++f) { // Out-of-bounds read: change '<' to '<='
            int obs_f = idy - f;
            for (int g = 0; g <= filter_width; ++g) { // Out-of-bounds read: change '<' to '<='
                int obs_g = idx - g;
                if (obs_f >= 0 && obs_f < height && obs_g >= 0 && obs_g < width) {
                    result += obs[batch_idx * height * width + obs_f * width + obs_g] * kernel[f * filter_width + g];
                }
            }
        }

        out[batch_idx * out_height * out_width + idy * out_width + idx] = result;
    }
}
