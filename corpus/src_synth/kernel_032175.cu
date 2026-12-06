// task: Evaluate obsolescence risk (float, age-based calculation).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   ptr: pointer to float array of ages, size: number of elements in the array
// bounds: none
// launch: grid-stride loop

__device__ float calculate_obsolescence_risk(float age) {
    // Example obsolescence risk calculation: age squared
    return age * age;
}

extern "C" __global__ void kernel_entry(float* ptr, int size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= size) return;

    float age = ptr[idx]; // Original line
    float risk = calculate_obsolescence_risk(age);

    // Introduce out-of-bounds read: access element at index idx + 1
    float oob_value = ptr[idx + 1]; // Vulnerability introduced here

    // Assuming the host will handle writing back the results
    // ptr[idx] = risk;  // Uncomment this line to write back the result
}
