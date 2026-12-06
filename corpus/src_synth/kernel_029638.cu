// task: Store nearest 2D site ID using integer coordinates and squared Euclidean distance.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   inputX: x-coordinate of the point to find the closest site for, 
//         inputY: y-coordinate of the point to find the closest site for,
//         sites: pointer to an array of site coordinates (pairs of integers),
//         distances: pointer to an output array where the squared Euclidean distance to the nearest site will be stored,
//         ids: pointer to an output array where the ID of the nearest site will be stored,
//         numSites: number of sites in the input array
// bounds: 0 <= inputX < 1024, 0 <= inputY < 1024, each site coordinate is a pair of integers within a reasonable range for this application (e.g., within a few thousand units),
// launch: gridDim.x * blockDim.x must be at least numSites
extern "C" __global__ void kernel_entry(int inputX, int inputY, const int* sites, float* distances, int* ids, int numSites) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numSites) return;

    long long x = static_cast<long long>(sites[idx * 2]);
    long long y = static_cast<long long>(sites[idx * 2 + 1]);
    long long dx = inputX - x;
    long long dy = inputY - y;
    float distSquared = static_cast<float>(dx * dx + dy * dy);
    
    // Injected WAW race: non-atomic write instead of atomicAdd
    distances[idx] = distSquared; // WAW race here
    ids[idx] = idx;
}
