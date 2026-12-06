// task: Extract 2D contours from a 3D labeled volume slice by slice (single slice)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   volume: input 3D volume, labels: output 2D contour mask, width: width of the volume, height: height of the volume, depth: depth of the volume, threshold: value to consider as contour
// bounds: width > 0, height > 0, depth = 1, all elements in volume are valid integers
// launch: grid size (width, height, 1), block size (1, 1, 1)

extern "C" __global__ void kernel_entry(int* volume, int* labels, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        long long idx = ((long long)y << 16) | x; // Convert 2D index to linear

        if (volume[idx] != volume[idx - 1]) labels[idx] = 1;
        if (volume[idx] != volume[idx + 1]) labels[idx] = 1;
        if (volume[idx] != volume[idx - width]) labels[idx] = 1;
        if (volume[idx] != volume[idx + width]) labels[idx] = 1;

        // Removed __syncthreads() to introduce race
    }
}
