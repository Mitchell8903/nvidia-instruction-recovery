// task: Apply Nagel-Schreckenberg Rule 1: Acceleration (int)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   inputArray: input data array (int), outputArray: output data array (int), N: size of the arrays
// bounds: 0 <= i < N for all accesses to inputArray and outputArray
// launch: Grid-stride loop with linear index calculation

extern "C" __global__ void kernel_entry(int* inputArray, int* outputArray, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // Acceleration rule
    if (inputArray[idx] < 254) {
        outputArray[idx] = inputArray[idx] + 1;  // WAW race introduced here
    } else {
        outputArray[idx] = 0;
    }
}
