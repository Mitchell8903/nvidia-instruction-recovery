// task: Generate a database of common adducts and their masses (float, constant memory)
// injection_type: waw_data_race

#include <cuda_runtime.h>
#define NUM_ADDUCTS 10

const float adductMasses[NUM_ADDUCTS] __device__ = {
    18.01528f,  // H2O
    46.06881f,  // C2H5OH
    30.06987f,  // NH3
    101.10509f, // CH3COOH
    58.04941f,  // CO2
    74.10381f,  // C2H2
    60.05176f,  // HNO3
    32.04097f,  // O2
    28.01348f,  // N2
    16.04246f   // O
};

extern "C" __global__ void kernel_entry(float* output) {
    unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < NUM_ADDUCTS) {
        output[index] = adductMasses[index];  // Remove atomicAdd to introduce WAW race
    }
}
