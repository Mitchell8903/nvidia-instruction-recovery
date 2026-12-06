// task: Apply 3x3 anisotropic diffusion with edge stopping function based on gradient magnitude
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in: input image, out: output image, grad: gradient magnitude, edge_stop: edge stopping function result
// bounds: in/out are of size width * height, grad and edge_stop are of size (width-2) * (height-2)
// launch: gridDim.x = (width + 15) / 16, blockDim.x = 16

extern "C" __global__ void kernel_entry(float* in, float* out, float* grad, float* edge_stop, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const long long idx = y * width + x;
    float laplacian = 0.0f;

    if (x > 0 && y > 0 && x < width - 1 && y < height - 1) {
        float Gx = grad[(y - 1) * (width - 2) + (x - 1)];
        float Gy = grad[(y - 1) * (width - 2) + (x)];
        laplacian = 0.25f * (in[idx - width] + in[idx + width] - 2 * in[idx]);
        laplacian += 0.25f * (in[idx - 1] + in[idx + 1] - 2 * in[idx]);
        laplacian -= Gx * Gx + Gy * Gy;
        laplacian *= edge_stop[y * (width - 2) + x];
    }

    // Inject WAW data race by removing atomicAdd and serializing writes
    out[idx] = in[idx] + laplacian; // Removed atomicAdd, no if guard for simplicity
}
