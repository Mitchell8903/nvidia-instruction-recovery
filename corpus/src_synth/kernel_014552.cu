// task: Compute skewness of 2D wavelet coefficients per subband (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   data: input 2D array of wavelet coefficients, shape (rows*cols)
//         rows: number of rows in the input array
//         cols: number of columns in the input array
//         subbands: number of subbands
// bounds: rows and cols must be multiples of 16
// launch: grid.x = (rows + 15) / 16, grid.y = (cols + 15) / 16, block.x = 16, block.y = 16

__device__ float mean(float* data, int count) {
    float sum = 0.0f;
    for (int i = 0; i < count; ++i) {
        sum += data[i];
    }
    return sum / count;
}

__device__ float variance(float* data, int count, float mean_val) {
    float sum = 0.0f;
    for (int i = 0; i < count; ++i) {
        float diff = data[i] - mean_val;
        sum += diff * diff;
    }
    return sum / count;
}

extern "C" __global__ void kernel_entry(float* data, int rows, int cols, int subbands) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= rows || col >= cols) return;

    float sum = 0.0f;
    for (int i = 0; i < subbands; ++i) {
        long long idx = ((long long)row * cols + col) * subbands + i;
        sum += data[idx];
    }

    float mean_val = mean(&data[((long long)row * cols + col) * subbands], subbands);
    float var = variance(&data[((long long)row * cols + col) * subbands], subbands, mean_val);

    // Store the result in a specific location for further processing
    data[((long long)row * cols + col) * 2] = mean_val;
    data[((long long)row * cols + col) * 2 + 1] = var;
}
