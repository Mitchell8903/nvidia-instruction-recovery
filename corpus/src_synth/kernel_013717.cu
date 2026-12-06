// task: MRI distortion correction, float, based on B0 field map
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in: input image data, out: output image data, b0: B0 field map, width: image width, height: image height, depth: image depth
// bounds: 0 <= x < width, 0 <= y < height, 0 <= z < depth
// launch: (width+255)/256 * ((height+255)/256) * ((depth+255)/256)
extern "C" __global__ void kernel_entry(float* in, float* out, const float* b0, int width, int height, int depth) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= width || y >= height || z >= depth) return;

    float b0_val = b0[z * width * height + y * width + x];
    float corrected_val = in[z * width * height + y * width + x] / b0_val;
    out[z * width * height + y * width + x] = corrected_val; // WAW data race here
}
