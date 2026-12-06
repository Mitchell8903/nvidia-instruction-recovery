// task: Fast Fourier Transform (FFT) 1D row-wise (float, in-place, shared memory)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input_data: float pointer to the input data array
// bounds: input_data is a 2D array with dimensions [rows][columns], where rows and columns are powers of two.
// launch: kernel must be launched with a grid size of [1, rows] and a block size of [columns/2, 1]
extern "C" __global__ void kernel_entry(float* input_data) {
    const int row = blockIdx.x;
    const int column = threadIdx.x * 2;
    
    __shared__ float shared_memory[2];
    
    // Load data into shared memory
    if (column < blockDim.x && row < gridDim.x) {
        long long index = (long long)row * blockDim.x * 2 + column;
        shared_memory[0] = input_data[index];
        shared_memory[1] = input_data[index + blockDim.x];
    }
    
    __syncthreads();
    
    // Perform butterfly operation
    if (column < blockDim.x / 2 && row < gridDim.x) {
        long long index = (long long)row * blockDim.x * 2 + column;
        float a_re = shared_memory[0];
        float a_im = 0.0f;
        float b_re = shared_memory[1];
        float b_im = 0.0f;
        
        // Perform the butterfly operation
        float t_re = b_re * __cosf((float)column * M_PI / (blockDim.x / 2));
        float t_im = -b_im * __sinf((float)column * M_PI / (blockDim.x / 2));
        input_data[index + blockDim.x] = a_re + t_re; // Out-of-bounds write
    }
}
