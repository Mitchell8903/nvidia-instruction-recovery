// task: Calculate average prediction for ensemble regression models (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   numModels - number of ensemble models (int)
// bounds: numModels > 0, gridDim.x * blockDim.x >= numModels
// launch: at least one block required

extern "C" __global__ void kernel_entry(int numModels, float* predictions) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numModels) {
        predictions[idx] = 0.0f; // Removed atomicAdd and replaced with plain non-atomic write
    }
}
