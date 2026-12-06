// task: Filter events by number of jets above a certain pT threshold (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   events: pointer to array of events (each event is an array of jet pTs), numEvents: number of events, numJets: total number of jets per event, pTThreshold: minimum pT for a jet to be counted
// bounds: events points to valid memory, numEvents and numJets are non-negative integers, pTThreshold is a float
// launch: grid stride loop, blocks should have at least one thread

extern "C" __global__ void kernel_entry(float* events, int numEvents, int numJets, float pTThreshold) {
    long long globalIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (globalIdx >= numEvents * numJets) return;

    int eventIdx = globalIdx / numJets;
    int jetIdx = globalIdx % numJets;

    __shared__ float sharedJets[256];
    sharedJets[threadIdx.x] = events[globalIdx];  // Vulnerability: out-of-bounds read
    __syncthreads();

    if (threadIdx.x == 0) {
        int count = 0;
        for (int i = 0; i < numJets; ++i) {
            if (sharedJets[i] >= pTThreshold) {
                ++count;
            }
        }
        events[eventIdx * numEvents + jetIdx] = static_cast<float>(count);
    }
}
