// task: Apply a morphological watershed algorithm to a 3D `float` volume (one propagation step)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: input 3D volume, output: output 3D volume, markers: marker image
// bounds: input and output are of size width x height x depth, markers is same size but with int type
// launch: any valid grid/block configuration
extern "C" __global__ void kernel_entry(float* input, float* output, int* markers, int width, int height, int depth) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= width || y >= height || z >= depth) return;

    long long idx = (long long)x + y * width + z * width * height;

    int marker = markers[idx];
    float value = input[idx];

    if (marker == -1) {
        // Apply morphological watershed algorithm
        float min_value = value;
        for (int dx = -1; dx <= 1; ++dx) {
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dz = -1; dz <= 1; ++dz) {
                    if (dx == 0 && dy == 0 && dz == 0) continue;

                    int nx = x + dx;
                    int ny = y + dy;
                    int nz = z + dz;

                    if (nx < 0 || nx >= width || ny < 0 || ny >= height || nz < 0 || nz >= depth) continue;

                    long long nidx = (long long)nx + ny * width + nz * width * height;
                    float nvalue = input[nidx];

                    if (nvalue < min_value) {
                        min_value = nvalue;
                    }
                }
            }
        }

        // WAW data race vulnerability
        output[idx] = value - min_value;  // Removed atomicAdd and threadIdx.x check
    } else {
        output[idx] = value;
    }
}
