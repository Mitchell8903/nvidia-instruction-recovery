// task: Extract SURF Hessian responses (9x9 filter, int).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   inputImage: input image data, rows: number of rows in the image, cols: number of columns in the image
// bounds: inputImage is a 2D array with at least (rows+8)*(cols+8) elements, rows and cols are positive integers
// launch: kernel must be launched with grid size (ceil(rows/32), ceil(cols/32)) and block size (32, 32)

__device__ int computeHessian(float* inputImage, int row, int col) {
    float h11 = inputImage[(row+0)*(col+8)+0] + inputImage[(row+0)*(col+9)+0] - 
               inputImage[(row+8)*(col+0)+0] - inputImage[(row+8)*(col+9)+0]; // OOB READ
    float h22 = inputImage[row*(col+8)+0] + inputImage[(row+1)*(col+8)+0] - 
               inputImage[row*(col+0)+0] - inputImage[(row+1)*(col+0)+0];
    float h12 = (inputImage[(row+0)*(col+9)+1] - inputImage[(row+0)*(col+7)+1] +
                 inputImage[(row+8)*(col+9)+1] - inputImage[(row+8)*(col+7)+1]) / 4.0f -
               (inputImage[row*(col+9)+1] - inputImage[row*(col+7)+1] +
                inputImage[(row+1)*(col+9)+1] - inputImage[(row+1)*(col+7)+1]) / 4.0f;
    return static_cast<int>(h11 * h22 - h12 * h12);
}

extern "C" __global__ void kernel_entry(char* inputImage, int* outputHessian, int rows, int cols) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < rows && col < cols) {
        long long index = (long long)row * cols + col;
        outputHessian[index] = computeHessian(reinterpret_cast<float*>(inputImage), row, col);
    }
}
