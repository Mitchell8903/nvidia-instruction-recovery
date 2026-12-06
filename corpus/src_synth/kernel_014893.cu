// task: Identify overlapping clusters in a pixel detector (int)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   pixels[] - input array of pixel values (int), size - number of pixels, threshold - int threshold for overlap detection
// bounds: size > 0, threshold >= 0
// launch: grid stride loop, block size is determined by the kernel caller

__device__ bool are_pixels_overlapping(int p1, int p2, int threshold) {
    return abs(p1 - p2) <= threshold;
}

extern "C" __global__ void kernel_entry(int* pixels, int size, int threshold, int* result) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        for (long long i = 0; i < size; ++i) {
            if (are_pixels_overlapping(pixels[idx], pixels[i], threshold)) {
                result[0]++; // WAW race: multiple threads write to the same address without coordination
            }
        }
    }
}
