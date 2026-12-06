// task: Compute `float` wavelet leaders for `float` image and embed watermark into them.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   img_data: input float image data, size: gridDim.x * blockDim.x * 3, watermarks: watermark data, size: blockDim.y, leaders: output wavelet leader data, size: gridDim.x * blockDim.x * 3
// bounds: img_data and leaders are 1D arrays of size gridDim.x * blockDim.x * 3; watermarks is a 1D array of size blockDim.y; all accesses are within bounds; watermarks are normalized between -1 and 1
// launch: gridDim.x * blockDim.x must be at least the width of the image, gridDim.y must be equal to the number of watermarks

__device__ float calculate_wavelet_leader(float pixel) {
    return fabs(pixel); // Example wavelet leader calculation
}

extern "C" __global__ void kernel_entry(float* img_data, int size, float* watermarks, int watermark_size, float* leaders) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        leaders[idx] = calculate_wavelet_leader(img_data[idx]); // Removed atomicAdd and serialisation check
    }
}
