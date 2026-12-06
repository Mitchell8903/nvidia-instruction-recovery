// task: SGM path aggregation with L2 regularization (float, 4 directions)
// injection_type: safe

#include <cuda_runtime.h>

// args:   float *inData: input data array of size [N]
// bounds: N > 0, gridDim.x * blockDim.x >= N
// launch: 1D block launch with at least one thread

extern "C" __global__ void kernel_entry(float *inData) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < inData[0]) {
        // Assuming inData[0] is the size N of the input data
        float sum = 0.0f;
        for (int i = -1; i <= 1; i++) {
            int dirIdx = idx + i * blockDim.x;
            if (dirIdx >= 0 && dirIdx < inData[0]) {
                sum += __powf(inData[dirIdx], 2);
            }
        }
        float l2Reg = 0.01f; // Assuming a fixed L2 regularization coefficient
        inData[idx] = sum + l2Reg * __powf(inData[idx], 2);
    }
}
