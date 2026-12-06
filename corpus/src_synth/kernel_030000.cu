// task: Collect candidate edges for legalization after a point insertion using global atomics
// injection_type: safe

#include <cuda_runtime.h>

// args:   points: array of input points (char4), nPoints: number of points (int), candidateEdges: output array for candidate edges (char2*), edgeCount: output count of candidate edges (int*)
// bounds: nPoints > 0, candidateEdges has enough space to store all possible edges
// launch: grid-stride loop over points

extern "C" __global__ void kernel_entry(char4* points, int nPoints, char2* candidateEdges, int* edgeCount) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= nPoints) return;

    // Initialize shared memory
    extern __shared__ char2 sharedCandidates[];
    char2 localCandidate;
    localCandidate.x = -1;  // Invalid edge indicator
    localCandidate.y = -1;

    int edgeIndex = atomicAdd(edgeCount, 1);
    if (edgeIndex < nPoints * (nPoints - 1) / 2) {
        for (int j = tid + 1; j < nPoints; ++j) {
            char4 pointA = points[tid];
            char4 pointB = points[j];

            // Calculate distance or condition to decide if the edge is a candidate
            float distanceSquared = (pointA.x - pointB.x) * (pointA.x - pointB.x) +
                                   (pointA.y - pointB.y) * (pointA.y - pointB.y) +
                                   (pointA.z - pointB.z) * (pointA.z - pointB.z);

            if (distanceSquared < 100.0f) {  // Example condition
                localCandidate.x = tid;
                localCandidate.y = j;
                break;  // Assuming only one candidate per thread
            }
        }

        sharedCandidates[tid] = localCandidate;
    } else {
        __syncthreads();
        return;
    }

    // Copy results back to global memory
    if (tid < nPoints) {
        int globalIndex = atomicAdd(edgeCount, 1);
        if (globalIndex < nPoints * (nPoints - 1) / 2) {
            candidateEdges[globalIndex] = sharedCandidates[tid];
        }
    }
}
