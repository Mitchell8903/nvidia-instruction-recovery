// task: Photoacoustic Tomography (PAT) reconstruction, float, universal backprojection algorithm
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   src_data: pointer to 2D source data array (float*), dimensions (int width, int height)
// bounds: src_data is a valid pointer to a 2D array of floats with dimensions width x height
// launch: grid-stride loop, blocks per grid determined by compute capability

__device__ float clamp(float value, float min_val, float max_val) {
    if (value < min_val) return min_val;
    if (value > max_val) return max_val;
    return value;
}

extern "C" __global__ void kernel_entry(float* src_data, int width, int height) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= width || idy >= height) return;

    float value = src_data[idy * width + idx]; // OOB READ
    value = clamp(value, 0.0f, 1.0f);

    src_data[idy * width + idx] = value;
}
