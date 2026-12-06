// task: Evaporate pheromone matrix using __fmul_rn instruction (float).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   pheromones: pointer to the pheromone matrix, rate: evaporation rate as a float
// bounds: pheromones is a 2D array with dimensions [rows][cols], rate is a valid float value (0 <= rate < 1)
// launch: grid-stride loop over rows and cols, each thread updates one cell

__device__ float fmul_rn(float a, float b) {
    return __fmul_rn(a, b);
}

extern "C" __global__ void kernel_entry(char* pheromones, int rows, int cols, float rate) {
    long long idx = blockIdx.y * (long long)cols + blockIdx.x * blockDim.y * blockDim.x +
                     threadIdx.y * blockDim.x + threadIdx.x;

    if (idx <= (long long)rows * cols) {  // Change from "<" to "<=" to introduce oob_read
        float* pheromone_ptr = reinterpret_cast<float*>(pheromones);
        pheromone_ptr[idx] = fmul_rn(pheromone_ptr[idx], rate);
    }
}
