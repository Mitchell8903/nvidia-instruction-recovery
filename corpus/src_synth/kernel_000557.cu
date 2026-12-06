// task: DIA SpMV for float, output vector y pre-filled
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A - input matrix in CSR format (rowPtr, colIdx, values), x - input vector, y - output vector
// bounds: rowPtr and colIdx are within bounds for the given matrix size; x and y have at least as many elements as specified by the number of rows in the matrix
// launch: gridDim.x * blockDim.x should be at least equal to the number of rows in the matrix

extern "C" __global__ void kernel_entry(float* rowPtr, float* colIdx, float* values, float* x, float* y, int numRows) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (row < numRows) {
        float sum = 0.0f;
        
        for (int idx = __ldg(&rowPtr[row]); idx < __ldg(&rowPtr[row + 1]); ++idx) {
            int col = __ldg(&colIdx[idx]);
            float value = __ldg(&values[idx]);
            
            sum += value * x[col];
        }
        
        // Removed the synchronization barrier here
        y[row] = sum; // Race condition: read before write
    }
}
