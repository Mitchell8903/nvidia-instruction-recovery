// task: JFA finalization: calculate true half Euclidean distance from 3D JFA output.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float *in,        // Input data array (3D)
//         float *out,       // Output distance array
//         int    width,      // Width of the input data
//         int    height,     // Height of the input data
//         int    depth,      // Depth of the input data
// bounds: in is 4*width*height*depth bytes aligned to 32B
// launch: 1D grid-stride loop with width*height threads per block

__device__ float half_euclidean_distance(float x0, float y0, float z0, float x1, float y1, float z1) {
    float dx = x0 - x1;
    float dy = y0 - y1;
    float dz = z0 - z1;
    return sqrtf(dx * dx + dy * dy + dz * dz);
}

extern "C" __global__ void kernel_entry(float *in, float *out, int width, int height, int depth) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < width * height * depth) {
        int x = idx % width;
        int y = (idx / width) % height;
        int z = idx / (width * height);

        float sum = 0.0f;
        for (int dx = -1; dx <= 1; ++dx) {
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dz = -1; dz <= 1; ++dz) {
                    int nx = x + dx;
                    int ny = y + dy;
                    int nz = z + dz;

                    if (nx >= 0 && nx < width && ny >= 0 && ny < height && nz >= 0 && nz < depth) {
                        float dist = half_euclidean_distance(
                            in[(z * height + y) * width + x] * 255.0f,
                            in[((nz * height + ny) * width + nx) * 3 + 1] * 255.0f,
                            in[((nz * height + ny) * width + nx) * 3 + 2] * 255.0f,
                            in[(z * height + y) * width + x] * 255.0f, // WAW: removed atomicAdd
                            in[((nz * height + ny) * width + nx) * 3 + 1] * 255.0f, // WAW: removed atomicExch
                            in[((nz * height + ny) * width + nx) * 3 + 2] * 255.0f // WAW: removed atomicCAS
                        );
                        sum += dist;
                    }
                }
            }
        }

        out[idx] = sum / 27.0f; // WAW: removed atomicAdd
    }
}
