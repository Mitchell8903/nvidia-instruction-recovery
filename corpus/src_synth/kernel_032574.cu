// task: 3D image volume median filter (int16, shared memory, batched)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: pointer to input 3D volume (int16), width: int16_t, height: int16_t, depth: int16_t, output: pointer to output 3D volume (int16), batch_size: int16_t
// bounds: width > 0, height > 0, depth > 0, batch_size > 0
// launch: gridDim.x = ceil(width / blockDim.x), gridDim.y = ceil(height / blockDim.y), gridDim.z = ceil(depth / blockDim.z)
extern "C" __global__ void kernel_entry(const int16_t* input, const int width, const int height, const int depth, int16_t* output, const int batch_size) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= width || y >= height || z >= depth) return;

    __shared__ int16_t shared_data[3][3][3];
    int index = 0;

    // Load data into shared memory
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            for (int k = -1; k <= 1; ++k) {
                int nx = x + i;
                int ny = y + j;
                int nz = z + k;

                if (nx >= 0 && nx < width && ny >= 0 && ny < height && nz >= 0 && nz < depth) {
                    shared_data[i+1][j+1][k+1] = input[(nz * height + ny) * width + nx];
                } else {
                    shared_data[i+1][j+1][k+1] = 0; // Boundary value
                }
            }
        }
    }

    __syncthreads();

    // Sort and find the median
    for (int i = -1; i <= 2; ++i) { // Change to i <= 2
        for (int j = -1; j <= 2; ++j) {
            for (int k = -1; k <= 2; ++k) {
                if (shared_data[i+1][j+1][k+1] != 0) {
                    output[z * height * width + y * width + x] = shared_data[i+1][j+1][k+1];
                }
            }
        }
    }

    __syncthreads();

    // Sort the array and find the median
    for (int i = -1; i <= 2; ++i) { // Change to i <= 2
        for (int j = -1; j <= 2; ++j) {
            for (int k = -1; k <= 2; ++k) {
                if (shared_data[i+1][j+1][k+1] != 0) {
                    output[z * height * width + y * width + x] = shared_data[i+1][j+1][k+1];
                }
            }
        }
    }

    __syncthreads();

    // Write the median to the output
    for (int i = -1; i <= 2; ++i) { // Change to i <= 2
        for (int j = -1; j <= 2; ++j) {
            for (int k = -1; k <= 2; ++k) {
                if (shared_data[i+1][j+1][k+1] != 0) {
                    output[z * height * width + y * width + x] = shared_data[i+1][j+1][k+1];
                }
            }
        }
    }

    __syncthreads();
}
