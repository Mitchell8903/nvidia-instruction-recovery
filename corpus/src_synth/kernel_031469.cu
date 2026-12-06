// task: Conditional update of cell property based on threshold (double, if-else logic)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   double value - input value to compare against threshold
// bounds: value is a valid double
// launch: grid-stride loop; block size and stride must be 1
extern "C" __global__ void kernel_entry(double* values, const double* thresholds, const int* flags, double threshold, int num_cells) {
    long long cell_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (cell_id >= static_cast<long long>(num_cells)) return;

    if (flags[cell_id] != 0 && values[cell_id] > threshold) {
        values[cell_id] = threshold;
    }

    // Removed __syncthreads() to introduce WAR data race
}
