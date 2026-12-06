// task: Compute histogram of 3D scalar field values (float to int)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in: input 3D field values, out: output histogram, width: field width, height: field height, depth: field depth
// bounds: in points to a 3D field with float values, out points to an array of length max_value+1 for the histogram
// launch: requires grid-stride loops and full block synchronization

__device__ int getLinearIndex(int x, int y, int z, int width, int height) {
    return (z * height + y) * width + x;
}

extern "C" __global__ void kernel_entry(float* in, int* out, int width, int height, int depth, int max_value) {
    int linearIndex = blockIdx.x * blockDim.x + threadIdx.x;
    if (linearIndex >= width * height * depth) return;

    int x = linearIndex % width;
    int y = (linearIndex / width) % height;
    int z = linearIndex / (width * height);

    float value = in[getLinearIndex(x, y, z, width, height)];
    int bin = static_cast<int>(value);

    if (bin >= 0 && bin <= max_value) {
        out[bin] += 1; // Injected WAW race
    }
}
