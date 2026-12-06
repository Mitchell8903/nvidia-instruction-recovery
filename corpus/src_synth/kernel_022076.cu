// task: Evaluate travel distance for TSP permutation (int array) chromosomes.
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* distances, int* chromosomes, float* results, int nCities) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= nCities) return;

    long long totalDistance = 0;
    for (int i = 0; i < nCities - 1; ++i) {
        int cityA = chromosomes[tid * nCities + i];
        int cityB = chromosomes[tid * nCities + i + 1];
        if (cityA >= nCities || cityB >= nCities) continue;
        totalDistance += distances[cityA * nCities + cityB];
    }
    results[tid] = static_cast<float>(totalDistance);
    results[tid] = totalDistance;  // Out-of-bounds write
}
