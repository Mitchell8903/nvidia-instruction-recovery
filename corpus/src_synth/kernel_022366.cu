// task: ACS local pheromone update along ant's current edge (tau = (1-xi)*tau + xi*tau0) (double).
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    double *pheromones,        // [in/out] array of pheromone values
    const double *pheromone0s,  // [in] array of initial pheromone values
    const char *edgeIndices,     // [in] indices of edges being traversed by ants
    const float *xiValues,       // [in] intensities of the pheromone update for each ant
    int edgeCount                // [in] number of edges being updated
) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < edgeCount) {
        int edgeIndex = edgeIndices[index];
        double tau0 = pheromone0s[edgeIndex];  // Out-of-bounds READ here: edgeIndex might be equal to edgeCount
        double xi = xiValues[index];
        double &tau = pheromones[edgeIndex];
        tau = (1.0 - xi) * tau + xi * tau0;
    }
}
