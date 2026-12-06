// task: SART forward projection, half, ray tracing, texture memory for volume
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   projVolume (output), srcVolume (input), sinogram (input)
// bounds: projVolume and srcVolume must be large enough to accommodate their dimensions
// launch: gridDim.x = width, gridDim.y = height, blockDim.x = width / blockDim.x, blockDim.y = 1

extern "C" __global__ void kernel_entry(float* projVolume, const float* srcVolume, const float* sinogram) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= gridDim.x) return;

    float sum = 0.0f;
    for (int y = 0; y < blockDim.y; ++y) {
        int idx = x * blockDim.y + y;
        float angle = static_cast<float>(idx) / blockDim.y * M_PI * 2.0f;
        float sx = cos(angle);
        float sy = sin(angle);

        for (int z = 0; z < blockDim.z; ++z) {
            int volIdx = x * blockDim.y * blockDim.z + y * blockDim.z + z;
            if (volIdx >= gridDim.x * blockDim.y * blockDim.z) break;

            float tx = srcVolume[volIdx];
            sum += tx * (sx * x + sy * y);
        }
    }

    // Removed __syncthreads() to introduce race
    projVolume[x] = sum;
}
