// task: Gaussian filter aggregation (float cost volume, 5x5 window, separable convolution)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input_volume (input float cost volume), output_volume (output float aggregated volume), width (int input width), height (int input height), depth (int input depth)
// bounds: 0 <= x < width, 0 <= y < height, 0 <= z < depth
// launch: gridDim.x = ceil(width / blockDim.x), gridDim.y = ceil(height / blockDim.y), gridDim.z = ceil(depth / blockDim.z)

extern "C" __global__ void kernel_entry(float* input_volume, float* output_volume, int width, int height, int depth) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x < width && y < height && z < depth) {
        float sum = 0.0f;
        __shared__ float shared_volume[5][5];

        // Load data into shared memory
        for (int i = -2; i <= 2; ++i) {
            int ix = x + i;
            if (ix >= 0 && ix < width) {
                shared_volume[i + 2][threadIdx.y] = input_volume[ix * height * depth + y * depth + z];
            } else {
                shared_volume[i + 2][threadIdx.y] = 0.0f;
            }
        }

        __syncthreads();

        // Apply Gaussian filter
        for (int i = -1; i <= 3; ++i) { // Shifted to introduce out-of-bounds read
            sum += shared_volume[threadIdx.x][i + 2];
        }

        // Store result in output volume
        output_volume[x * height * depth + y * depth + z] = sum / 25.0f;
    }
}
