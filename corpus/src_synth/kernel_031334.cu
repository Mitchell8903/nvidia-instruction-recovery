// task: Calculate well skin factor (double, using specific formula)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   factorA: double coefficient A
//         factorB: double coefficient B
//         inputArray: char* input array containing float values
//         outputArray: double* output array to store results
// bounds: inputArray and outputArray must be allocated with sufficient size for gridDim.x * blockDim.x elements
// launch: Launch with gridDim.x * blockDim.x threads, where each thread processes one element from inputArray

extern "C" __global__ void kernel_entry(double factorA, double factorB, char* inputArray, double* outputArray) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= gridDim.x * blockDim.x) return;

    float inputValue = static_cast<float>(inputArray[idx * sizeof(float)]);
    // Remove __syncthreads() here
    double result = factorA * inputValue * inputValue + factorB * inputValue;
    outputArray[idx] = result;
}
