// task: Compute 3D Lenia next state for float cells with a 5x5x5 kernel and zero boundaries.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   in: input 3D array of float values, out: output 3D array of float values, width: grid width, height: grid height, depth: grid depth
// bounds: in and out are at least width x height x depth in size
// launch: grid stride loop over the entire volume

extern "C" __global__ void kernel_entry(float* in, float* out, int width, int height, int depth) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x < 0 || x >= width || y < 0 || y >= height || z < 0 || z >= depth) {
        return;
    }

    float value = in[z * width * height + y * width + x];
    float sum = 0.0f;

    for (int dx = -2; dx <= 2; ++dx) {
        for (int dy = -2; dy <= 2; ++dy) {
            for (int dz = -2; dz <= 2; ++dz) {
                long long nx = x + dx;
                long long ny = y + dy;
                long long nz = z + dz;

                if (nx >= 0 && nx < width && ny >= 0 && ny < height && nz >= 0 && nz < depth) {
                    sum += in[nz * width * height + ny * width + nx];
                }
            }
        }
    }

    out[z * width * height + y * width + x] = value * (1.0f - value) * sum;
}
