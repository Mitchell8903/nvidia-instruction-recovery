// task: Compute pairwise genetic distances (e.g., Fst) for multiple populations, one locus.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   loci_data - pointer to device array of genotype data, each element is an integer representing a genotype at a locus
// bounds: loci_data is allocated and accessible for all grid/block indices
// launch: blocks_per_grid * threads_per_block >= number_of_loci

extern "C" __global__ void kernel_entry(int* loci_data, float* distances, int num_loci) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= num_loci) {
        return;
    }
    
    distances[idx] = 0.0f; // Initialize distance for this locus
    
    for (long long jdx = 0; jdx < num_loci; ++jdx) {
        if (jdx == idx) {
            continue; // Skip self-comparison
        }
        
        int locus1 = loci_data[idx];
        int locus2 = loci_data[jdx];
        
        // Calculate genetic distance, e.g., Fst
        float current_distance = abs(locus1 - locus2);
        if (current_distance > distances[idx]) {
            distances[idx] = current_distance;
        }
    }

    // Removed __syncthreads()
}
