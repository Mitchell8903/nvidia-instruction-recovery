// task: Identify events with specific final state particle content (int)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   int* events - input array of event data, each event is a sequence of particle IDs
// bounds: events points to valid memory and contains at least one element
// launch: grid stride loop over events

__device__ void checkEvent(int* events, int* results, long long eventId) {
    int numParticles = 0;
    while (events[eventId * 10 + numParticles] != -1) { // Assuming -1 marks the end of an event
        numParticles++;
    }

    bool hasFinalState = false;
    for (int i = 0; i < numParticles; i++) {
        if (events[eventId * 10 + i] == 13 || events[eventId * 10 + i] == -14) { // Example final state particles
            hasFinalState = true;
            break;
        }
    }

    results[eventId] = hasFinalState ? 1 : 0;
}

extern "C" __global__ void kernel_entry(int* events, int* results, long long numEvents) {
    for (long long i = blockIdx.x * blockDim.x + threadIdx.x; i < numEvents; i += gridDim.x * blockDim.x) {
        checkEvent(events, results, i);
    }
}
