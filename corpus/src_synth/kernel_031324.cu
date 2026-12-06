// task: Evaluate rock deformation from stress (double, elastic constitutive model)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* stress, double* strain, int num_elements) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;

    // Example deformation calculation: linear elastic model
    strain[idx] = stress[idx] + 1.0; // WAW race introduced here
}
