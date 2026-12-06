// task: Beamforming using steered response power (SRP) for localization (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   data - input signal array, numSamples - number of samples, micCoords - microphone coordinates, numMics - number of microphones, refCoord - reference microphone coordinate
// bounds: numSamples > 0, numMics > 1, micCoords is a valid pointer to [numMics][3] float values, refCoord is a valid pointer to [3] float values
// launch: gridDim.x * blockDim.x >= numSamples

__device__ float distance(float* p1, float* p2) {
    float dx = p1[0] - p2[0];
    float dy = p1[1] - p2[1];
    float dz = p1[2] - p2[2];
    return sqrtf(dx * dx + dy * dy + dz * dz);
}

__device__ float beamforming(float* data, float* micCoords, float* refCoord, int numMics) {
    float sum = 0.0f;
    for (int m = 0; m < numMics; ++m) {
        float dist = distance(micCoords + m * 3, refCoord);
        if (dist > 0.0f) {
            sum += data[m] / dist;
        }
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* data, float* micCoords, float* refCoord, float* output, int numSamples, int numMics) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numSamples) {
        // Remove the synchronization barrier
        // __syncthreads();
        
        output[idx] = beamforming(data + idx * numMics, micCoords, refCoord, numMics);
    }
}
