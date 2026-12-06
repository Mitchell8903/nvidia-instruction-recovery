// task: 3D forward Haar DWT with periodic padding and shared memory (float, X-slice)
// injection_type: safe

#include <cuda_runtime.h>

// args:   data_in: input data (3D array), stride_x: stride of X dimension, stride_y: stride of Y dimension, stride_z: stride of Z dimension, width: width of 3D array, height: height of 3D array, depth: depth of 3D array
// bounds: width is even, height is even, depth is even
// launch: grid size (1, 1, depth/2), block size (width/2, height/2, 1)
extern "C" __global__ void kernel_entry(float* data_in, float* data_out, int stride_x, int stride_y, int stride_z, int width, int height, int depth) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int z = blockIdx.z * 2 + threadIdx.z;

    if (x >= width / 2 || y >= height / 2 || z >= depth) return;

    __shared__ float shared_data[32][32];

    // Load data into shared memory
    if (x < width && y < height && z < depth) {
        shared_data[threadIdx.y][threadIdx.x] = data_in[z * stride_z + y * stride_y + x];
    }
    __syncthreads();

    // Perform Haar DWT in X direction
    for (int k = 1; k <= width / 2; k *= 2) {
        if (x < width - k && ((x % (2 * k)) == 0)) {
            shared_data[threadIdx.y][threadIdx.x] = (shared_data[threadIdx.y][threadIdx.x] + shared_data[threadIdx.y][threadIdx.x + k]) / 2.0f;
            shared_data[threadIdx.y][threadIdx.x + k] = (shared_data[threadIdx.y][threadIdx.x] - shared_data[threadIdx.y][threadIdx.x + k]) / 2.0f;
        }
        __syncthreads();
    }

    // Store results back to global memory
    if (x < width / 2 && y < height / 2 && z < depth) {
        data_out[z * stride_z + y * stride_y + x] = shared_data[threadIdx.y][threadIdx.x];
    }
}
