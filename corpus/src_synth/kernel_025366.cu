// task: Aggregate Random Forest predictions by averaging probabilities (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   float* predictions - pointer to device array of predictions, [0, 1]
// bounds: gridDim.x * blockDim.x == number of samples
// launch: gridDim.x * blockDim.x must be equal to the number of samples

extern "C" __global__ void kernel_entry(float* predictions) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < blockDim.x * gridDim.x) {
        float sum = 0.0f;
        for (int i = 0; i <= blockDim.x; ++i) { // Change from '<' to '<='
            long long globalIdx = idx + i * blockDim.x * gridDim.x;
            if (globalIdx >= blockDim.x * gridDim.x) break;
            sum += predictions[globalIdx];
        }
        predictions[idx] = sum / blockDim.x;
    }
}
