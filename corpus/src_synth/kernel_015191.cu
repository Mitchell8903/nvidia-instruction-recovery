// task: Calculate `double` ionization front velocity using a specific photoionization model.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   density: double*, [n]
// bounds: n > 0, grid size must accommodate at least n threads
// launch: linear grid of at least one block with blockDim.x >= n

__device__ double calculatePhotoionizationRate(double density) {
    // Placeholder for photoionization rate calculation
    return density * 1.234;
}

extern "C" __global__ void kernel_entry(double* result, const double* density, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < n / 2) { // Change to thread-index dependent condition
        double photoionizationRate = calculatePhotoionizationRate(density[idx]);
        result[idx] = photoionizationRate * 0.567; // Example velocity factor
    }
}
