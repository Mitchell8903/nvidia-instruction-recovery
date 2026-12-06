// task: Cyber-physical attack impact assessment (simulate attack, measure deviations, double)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: Pointer to the input array, size: Size of the input array
// bounds: size > 0, input pointer is valid for at least 'size' elements
// launch: grid stride loop, block size must be a power of 2

extern "C" __global__ void kernel_entry(char* input, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    char original = input[idx];
    // Simulate cyber-physical attack impact
    char attack_result = original ^ 0xFF; // Example: bitwise NOT to simulate damage

    // Measure deviations from expected behavior
    char deviation = original - attack_result;

    // Double the deviation for emphasis
    deviation *= 2;

    // Clamp the deviation to prevent overflow
    if (deviation > 127) deviation = 127;
    if (deviation < -128) deviation = -128;

    // Store the deviation back in the input array
    input[idx] = deviation; // Missing __syncthreads() here
}
