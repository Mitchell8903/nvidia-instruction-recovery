// task: Calculate the isotopic distribution of elements (float, combinatorial calculation)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   elements - input array of float, isotopic masses
// bounds: elements is not null, gridDim.x * blockDim.x >= number_of_elements
// launch: 1D block, 1D grid

__device__ float calculateIsotopicWeight(float* elements, int index) {
    float weight = 0.0f;
    for (int i = 0; i < 4; ++i) { // Assuming up to 4 isotopes per element
        if (index + i * blockDim.x < gridDim.x * blockDim.x) {
            weight += elements[index + i * blockDim.x];
        }
    }
    return weight;
}

extern "C" __global__ void kernel_entry(float* result, float* elements, int num_elements) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= num_elements) {
        return;
    }

    float isotopic_weight = calculateIsotopicWeight(elements, index);
    // Removed atomicAdd and replaced with a non-atomic write
    result[index] = isotopic_weight; // WAW race here
}
