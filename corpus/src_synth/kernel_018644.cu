// task: Resolve equivalence table (final pass) for DSU-based CCL using texture memory
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   data: input image data, width: image width, height: image height, output: output segmentation map
// bounds: width and height must be positive integers
// launch: grid-stride loop over all pixels, block size is (16, 16)
extern "C" __global__ void kernel_entry(const char* data, int width, int height, char* output) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int idx = y * width + x;
    const char pixel_value = data[idx];

    // Use texture memory to access the pixel value
    extern __shared__ char shared_data[];
    shared_data[threadIdx.x] = pixel_value;

    // Perform DSU-based CCL on the shared data
    int parent = threadIdx.x;
    for (int i = 1; i < blockDim.x; ++i) {
        if (parent != i && shared_data[i] == pixel_value) {
            parent = min(parent, i);
        }
    }

    // Write the segmentation result back to global memory without syncthreads
    output[idx] = parent;
}
