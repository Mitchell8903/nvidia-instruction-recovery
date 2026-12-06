// task: Fast JFA propagation step (float, variable jump distance) in 3D.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   data: input array of float values
//         jumps: input array of float jump distances
//         output: output array to store the propagated values
//         width: width of the grid in x direction
//         height: height of the grid in y direction
//         depth: depth of the grid in z direction
// bounds: 0 <= x < width, 0 <= y < height, 0 <= z < depth
// launch: width * height * depth grid, 1 block per element

extern "C" __global__ void kernel_entry(float* data, float* jumps, float* output, int width, int height, int depth) {
    long long idx = blockIdx.x + blockIdx.y * blockDim.x + blockIdx.z * blockDim.y * blockDim.x;
    if (idx >= width * height * depth) return;

    int x = idx % width;
    int y = (idx / width) % height;
    int z = idx / (width * height);

    float jump_dist = jumps[idx];
    if (jump_dist == 0.0f) {
        output[idx] = data[idx];
        return;
    }

    int new_x = x + static_cast<int>(floor(jump_dist));
    if (new_x < 0 || new_x >= width) return;

    // Injected WAW race: plain non-atomic write without serialisation
    output[idx] = data[new_x + y * width + z * width * height];
}
