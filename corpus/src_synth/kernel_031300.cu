// task: Evaluate rock permeability based on Kozeny-Carman correlation (double)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   permeability[output], porosity[input], meanPoreSize[input], k0[input]
// bounds: 1 <= gridDim.x * blockDim.x <= maxGridSize, 1 <= gridDim.y * blockDim.y <= maxGridSize, 
//        1 <= gridDim.z * blockDim.z <= maxGridSize
// launch: one thread per element

__device__ double calculatePermeability(double porosity, double meanPoreSize, double k0) {
    return k0 * pow(porosity, 2.0) / (1.649 * pow(meanPoreSize, 3.0));
}

extern "C" __global__ void kernel_entry(double* permeability, const double* porosity, const double* meanPoreSize, const double* k0) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridDim.x * blockDim.x * gridDim.y * blockDim.y * gridDim.z * blockDim.z) {
        double p = porosity[idx];
        double mp = meanPoreSize[idx];
        double k0_val = k0[idx]; // Move __syncthreads() before this line
        permeability[idx] = calculatePermeability(p, mp, k0_val);
    }
}
