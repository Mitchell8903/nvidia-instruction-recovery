// task: Generate cumulative probabilities for roulette wheel selection (float).
// injection_type: oob_read

// args:   inputProbabilities: float* - Pointer to array of probabilities, nElements: int - Number of elements in the probability array
// bounds: nElements must be greater than 0 and less than or equal to the size allocated for inputProbabilities
// launch: gridDim.x * blockDim.x >= nElements

extern "C" __global__ void kernel_entry(float* inputProbabilities, float* cumulativeProbabilities, int nElements) {
    long long globalIdx = blockIdx.x * blockDim.x + threadIdx.x;

    if (globalIdx < nElements) {
        // Initialize cumulative probability for the first element
        if (globalIdx == 0) {
            cumulativeProbabilities[0] = inputProbabilities[0];
        } else {
            // Accumulate probabilities in a grid-stride loop with bounds checking
            int stride = blockDim.x * gridDim.x;
            float tempCumulative = inputProbabilities[globalIdx];

            for (int s = stride; s > 0; s >>= 1) {
                if (globalIdx + s <= nElements) { // Injected out-of-bounds read
                    tempCumulative += cumulativeProbabilities[globalIdx + s];
                }
            }

            __syncthreads();

            // Write the result back to shared memory and then to global memory
            extern __shared__ float sharedMem[];
            int shIdx = threadIdx.x;
            if (shIdx < nElements) {
                sharedMem[shIdx] = tempCumulative;
            }
            __syncthreads();

            if (shIdx == 0) {
                cumulativeProbabilities[globalIdx] = sharedMem[threadIdx.x];
            }
        }
    }
}
