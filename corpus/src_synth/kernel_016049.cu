// task: Perform 3D trilinear interpolation with explicit L2 cache hints for source reads (float).
// injection_type: safe

#include <cuda_runtime.h>

// args:   src_data: input 3D array, out_data: output array, x, y, z: interpolation coordinates
// bounds: src_data is a valid 3D array of size width x height x depth, x, y, z are within the range [0, width-1], [0, height-1], [0, depth-1]
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height, gridDim.z * blockDim.z >= depth
extern "C" __global__ void kernel_entry(float* src_data, float* out_data, float x, float y, float z, int width, int height, int depth) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width) return;

    int i0 = static_cast<int>(x);
    int j0 = static_cast<int>(y);
    int k0 = static_cast<int>(z);

    float tx = x - i0;
    float ty = y - j0;
    float tz = z - k0;

    __shared__ float cache[4][4][4];
    
    // Load data into shared memory with L2 cache hints
    for (int ki = 0; ki < 2; ++ki) {
        for (int ji = 0; ji < 2; ++ji) {
            for (int ii = 0; ii < 2; ++ii) {
                int i = i0 + ii;
                int j = j0 + ji;
                int k = k0 + ki;
                if (i >= width || j >= height || k >= depth) continue;
                cache[ki][ji][ii] = __ldca(src_data + (k * height + j) * width + i);
            }
        }
    }

    __syncthreads();

    float interpolated_value = 0.0f;
    for (int ki = 0; ki < 2; ++ki) {
        for (int ji = 0; ji < 2; ++ji) {
            for (int ii = 0; ii < 2; ++ii) {
                float weight = (1 - tx + static_cast<float>(ii)) * (1 - ty + static_cast<float>(ji)) * (1 - tz + static_cast<float>(ki));
                interpolated_value += cache[ki][ji][ii] * weight;
            }
        }
    }

    out_data[idx] = interpolated_value;
}
