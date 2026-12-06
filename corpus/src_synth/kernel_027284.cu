// task: Perform 2D Forward LeGall 5/3 Wavelet Transform with symmetric boundary extension (int)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input_data [input data array], output_data [output data array]
// bounds: input_data must have dimensions that are multiples of 8 in both width and height
// launch: gridDim.x * blockDim.x must be equal to the number of columns in input_data,
//         gridDim.y * blockDim.y must be equal to the number of rows in input_data
extern "C" __global__ void kernel_entry(int* input_data, int* output_data) {
    const long long idx = blockIdx.y * blockDim.y * gridDim.x * blockDim.x + 
                          blockIdx.x * blockDim.x + threadIdx.y * blockDim.x + threadIdx.x;
    const int width = gridDim.x * blockDim.x;
    const int height = gridDim.y * blockDim.y;

    __shared__ int shared_data[16][16];

    // Load data into shared memory with symmetric boundary extension
    if (threadIdx.x < 8 && threadIdx.y < 8) {
        int row = threadIdx.y;
        int col = threadIdx.x;

        if (idx + row * width >= height * width || idx + col >= width) {
            // Boundary condition: extend symmetrically
            shared_data[row][col] = input_data[(height - 1 - (row & 7)) * width + (width - 1 - (col & 7))];
        } else {
            shared_data[row][col] = input_data[idx + row * width + col];
        }
    }

    __syncthreads();

    // Forward LeGall 5/3 Wavelet Transform
    if (threadIdx.x < 8 && threadIdx.y < 8) {
        int a = shared_data[threadIdx.y][threadIdx.x];
        int b = shared_data[(threadIdx.y + 1) % 8][threadIdx.x];
        int c = shared_data[threadIdx.y][(threadIdx.x + 1) % 8];
        int d = shared_data[(threadIdx.y + 1) % 8][(threadIdx.x + 1) % 8];

        int e = (a + b + c + d) / 4;
        int f = a - e;
        int g = b - e;
        int h = c - e;
        int i = d - e;

        output_data[idx] = e;
        if (threadIdx.x % 2 == 0) {
            output_data[idx + width / 2] = f;
            output_data[idx + (width / 2) * height] = g;
            output_data[idx + ((width / 2) * height) + (width / 2)] = h;
            output_data[idx + ((width / 2) * height) + (width / 2) * (height - 1)] = i;
        }
    }
}
