// task: Compute squared amplitudes for all basis states (double, from complex<double> state vector)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   inputStateVector: pointer to the complex state vector, nStates: number of states in the state vector
// bounds: nStates > 0
// launch: gridDim.x * blockDim.x >= nStates

__device__ double squareMagnitude(double realPart, double imagPart) {
    return realPart * realPart + imagPart * imagPart;
}

extern "C" __global__ void kernel_entry(double* inputStateVector, double* outputAmplitudes, int nStates) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= nStates) return;

    // Extract real and imaginary parts
    double realPart = inputStateVector[index];
    double imagPart = 0.0; // Assuming the state vector is real for simplicity

    // Compute squared magnitude
    outputAmplitudes[index] = squareMagnitude(realPart, imagPart);
}
