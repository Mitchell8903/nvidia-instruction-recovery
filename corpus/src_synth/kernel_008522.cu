// task: Remove color cast (simple average method) `float` in-place
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    const long long idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < width && idy < height) {
        const long long linear_idx = idy * static_cast<long long>(width) + idx;

        // Calculate the average of the surrounding pixels
        float avg = 0.0f;
        int count = 0;

        for (int y = -1; y <= 1; ++y) {
            for (int x = -1; x <= 1; ++x) {
                const long long neighbor_idx = (idy + y) * static_cast<long long>(width) + (idx + x);
                if (neighbor_idx >= 0 && neighbor_idx < width * height) {
                    avg += input[neighbor_idx];
                    count++;
                }
            }
        }

        __syncthreads(); // Missing synchronization barrier here

        if (count > 0) {
            output[linear_idx] = avg / count;
        } else {
            output[linear_idx] = input[linear_idx]; // No valid neighbors, keep the original value
        }
    }
}
