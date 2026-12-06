// task: Compute the spatial distribution of vehicle emissions (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   emissions: pointer to the array of vehicle emissions (float)
// bounds: gridDim.x * blockDim.x <= number_of_emissions
// launch: at least one block, each thread processes one emission

extern "C" __global__ void kernel_entry(float* emissions) {
    const int tid = threadIdx.x;
    const long long idx = static_cast<long long>(tid);

    // Bounds check
    if (idx >= blockDim.x * gridDim.x) return;

    // Shared memory is not needed for this simple task, but it's allocated for demonstration
    __shared__ float shared_emission;

    // Load emission into shared memory
    shared_emission = emissions[idx];
    // Removed the second __syncthreads()

    // Perform some operation (e.g., square the emission value)
    shared_emission *= shared_emission;
    __syncthreads();

    // Store result back to global memory
    emissions[idx] = shared_emission;
}
