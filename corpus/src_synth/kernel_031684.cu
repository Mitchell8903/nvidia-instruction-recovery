// task: Transient stability margin calculation (energy function method, double)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ double calculateEnergy(double* data, int size) {
    double energy = 0.0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < size; i += blockDim.x * gridDim.x) {
        double value = data[i];
        if (value > 1.0 || value < -1.0) {
            energy += (value - 1.0);
        } else {
            energy += (value + 1.0);
        }
    }
    return energy;
}

extern "C" __global__ void kernel_entry(double* data, double* result, int size) {
    *result = calculateEnergy(data, size); // Removed __syncthreads()
}
