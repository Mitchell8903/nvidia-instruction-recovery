// task: Perform feature selection by variance thresholding (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   data: pointer to input data matrix (rows x cols) [float*]
//         means: pointer to means array (cols) [float*]
//         variances: pointer to variances array (cols) [float*]
//         threshold: variance threshold for feature selection [float]
// bounds: grid.x = rows, grid.y = 1, block.x = cols
// launch: one thread per column
extern "C" __global__ void kernel_entry(float* data, float* means, float* variances, float threshold) {
    int col = blockIdx.x;
    
    if (col >= blockDim.x) return;
    
    float mean = means[col];
    float variance = variances[col];
    
    // Remove the sync barrier to introduce WAR
    for (long long row = 0; row < gridDim.x; ++row) {
        long long idx = row * blockDim.x + col;
        data[idx] -= mean;
        // Removed __syncthreads()
        data[idx] /= sqrt(variance);
    }
}
