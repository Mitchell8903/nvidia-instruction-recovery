// task: Perform parallel filtering of MS/MS spectra by charge state using `__ballot_sync` (int, `__ballot_sync`)
// injection_type: war_data_race

// args:   inData: input spectrum data, outFiltered: output filtered spectrum, chargeStateMask: mask for which charge states to keep, numPeaks: number of peaks in the spectrum
// bounds: 0 <= chargeStateMask < 2^31, 0 <= numPeaks < 2^31
// launch: grid stride loop with block size of 256

#include <cuda_runtime.h>

__device__ int extractChargeState(int peak) {
    // Assuming the charge state is stored in the least significant byte of the integer
    return peak & 0xFF;
}

extern "C" __global__ void kernel_entry(const int* inData, int* outFiltered, const int* chargeStateMask, int numPeaks) {
    const long long globalIdx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (globalIdx >= static_cast<long long>(numPeaks)) {
        return;
    }
    
    const int peak = inData[globalIdx];
    const int chargeState = extractChargeState(peak);
    
    // Check if the current charge state is in the mask
    const unsigned int ballot = __ballot_sync(0xFFFFFFFF, (chargeStateMask[chargeState >> 5] & (1 << (chargeState & 31))) != 0);
    if (__popc(ballot) == 0) {
        return;
    }
    
    // Remove the synchronization barrier
    // __syncthreads();
    
    outFiltered[threadIdx.x] = peak;
}
