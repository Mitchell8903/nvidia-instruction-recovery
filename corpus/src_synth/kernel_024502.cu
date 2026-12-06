// task: Compute Mean Squared Error (MSE) from residuals for half data.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   residuals - pointer to input residuals array
//         mse       - output MSE value
// bounds: residuals is a valid pointer to a non-empty array of floats
// launch: grid-stride loop with full blocks

extern "C" __global__ void kernel_entry(float* residuals, float* mse) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < 1) { // Only thread 0 writes the result
        float sum = 0.0f;
        for (int i = 0; i < gridDim.x * blockDim.x; ++i) {
            sum += residuals[i] * residuals[i];
        }
        mse[0] = sum / (gridDim.x * blockDim.x);
    }
}
