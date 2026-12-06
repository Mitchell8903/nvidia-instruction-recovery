// task: Compute surface tension force using a threshold for color field gradient (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   d_colorField: input color field (float), d_output: output force field (float), width: grid width, height: grid height, threshold: float threshold for gradient
// bounds: width and height are positive integers
// launch: 1 block with width x height threads

extern "C" __global__ void kernel_entry(float* d_colorField, float* d_output, int width, int height, float threshold) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < width && idy < height) {
        // Compute gradient around the current pixel
        float sumGradient = 0.0f;

        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                if (dx != 0 || dy != 0) {
                    int i = idx + dx;
                    int j = idy + dy;

                    // Bounds check
                    if (i >= 0 && i < width && j >= 0 && j < height) {
                        float gradient = d_colorField[j * width + i] - d_colorField[idy * width + idx];
                        sumGradient += gradient;
                    }
                }
            }
        }

        // Apply threshold to the gradient
        float force = sumGradient > threshold ? 1.0f : 0.0f;

        // Write result to output field (missing __syncthreads() before write)
        d_output[idy * width + idx] = force;
    }
}
