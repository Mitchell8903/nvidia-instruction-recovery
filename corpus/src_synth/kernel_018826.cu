// task: Generate distance map to the nearest *background* pixel for `float` input
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   in: input image data, out: output distance map, width: image width, height: image height, background_value: float value indicating background pixels
// bounds: width > 0, height > 0, in and out arrays are sufficiently large for the given dimensions
// launch: grid stride loop with dynamic shared memory if necessary

extern "C" __global__ void kernel_entry(float* in, float* out, int width, int height, float background_value) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < width && idy < height) {
        const int linear_idx = idy * width + idx;
        if (in[linear_idx] == background_value) {
            out[linear_idx] = 0.0f;
        } else {
            float min_dist = __FLT_MAX__;
            for (int y = -1; y <= 1; ++y) {
                for (int x = -1; x <= 1; ++x) {
                    int nx = idx + x;
                    int ny = idy + y;
                    if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                        float dist = in[ny * width + nx];
                        if (dist == background_value) {
                            min_dist = fmin(min_dist, sqrtf(x * x + y * y));
                        }
                    }
                }
            }
            out[linear_idx] = min_dist;  // Removed __syncthreads() here to introduce WAR
        }
    }
}
