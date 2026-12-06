// task: Compute fracture conductivity based on aperture (double, cubic law)
// injection_type: safe

#include <cuda_runtime.h>

// args:   d_aperture: double* - input array of apertures
// bounds: N is the size of the input array
// launch: grid-stride loop over all elements

__device__ double calculate_conductivity(double aperture) {
    return 1.0 / (aperture * aperture);
}

extern "C" __global__ void kernel_entry(double* d_aperture, double* d_conductivity, long long N) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        d_conductivity[idx] = calculate_conductivity(d_aperture[idx]);
    }
}
