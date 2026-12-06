// task: Simulate Cherenkov photon emission per track segment (double)
// injection_type: safe

#include <cuda_runtime.h>

// args:   double* trackSegments: input array of track segments, each segment has start and end coordinates (x0, y0, z0, x1, y1, z1)
//         double* photonCounts: output array to store the number of photons emitted per track segment
// bounds: trackSegments is at least size 2 * numSegments; photonCounts is at least size numSegments
// launch: at least one thread per segment

__device__ double distance(double x0, double y0, double z0, double x1, double y1, double z1) {
    return sqrt((x1 - x0) * (x1 - x0) + (y1 - y0) * (y1 - y0) + (z1 - z0) * (z1 - z0));
}

__device__ double cherenkov(double velocity, double speedOfLight) {
    return velocity / speedOfLight;
}

extern "C" __global__ void kernel_entry(const double* trackSegments, double* photonCounts, int numSegments, double speedOfLight) {
    const int segmentIndex = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (segmentIndex >= numSegments) {
        return;
    }
    
    const double x0 = trackSegments[segmentIndex * 6];
    const double y0 = trackSegments[segmentIndex * 6 + 1];
    const double z0 = trackSegments[segmentIndex * 6 + 2];
    const double x1 = trackSegments[segmentIndex * 6 + 3];
    const double y1 = trackSegments[segmentIndex * 6 + 4];
    const double z1 = trackSegments[segmentIndex * 6 + 5];
    
    const double segmentLength = distance(x0, y0, z0, x1, y1, z1);
    const double velocity = segmentLength / (blockDim.x * blockDim.y * blockDim.z); // Simplified for example purposes
    
    const double photons = cherenkov(velocity, speedOfLight) * segmentLength;
    
    photonCounts[segmentIndex] = photons;
}
