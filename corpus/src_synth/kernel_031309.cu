// task: Evaluate permeability reduction due to fines migration (double, porosity dependent)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   porosity: double, porosity of the material
// bounds: porosity must be between 0 and 1
// launch: grid-stride loop over all elements in the input array

__device__ double calculatePermeabilityReduction(double porosity) {
    return 1.0 - pow(porosity, 2.5);
}

extern "C" __global__ void kernel_entry(double *permeabilityArray, int numElements, double porosity) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < numElements) {
        permeabilityArray[idx] *= calculatePermeabilityReduction(porosity);  // Removed __syncthreads()
    }
}
