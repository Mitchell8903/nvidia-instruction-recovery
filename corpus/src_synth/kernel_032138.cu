// task: Apply weighted moving average for demand (float, pre-calculated weights).
// injection_type: safe

#include <cuda_runtime.h>

// args:   data - input float array representing demand
//         weights - input float array representing pre-calculated weights
//         output - output float array to store weighted moving average
//         N - number of elements in the data array
// bounds: 0 <= i < N, 0 <= j < N, where N is the size of the data array
// launch: grid-stride loop over N

extern "C" __global__ void kernel_entry(float* data, float* weights, float* output, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < N) {
        float sum = 0.0f;
        for (int i = 0; i < N; ++i) {
            if (i - idx >= 0 && i - idx < N) {
                sum += data[i] * weights[idx - i];
            }
        }
        output[idx] = sum;
    }
}
