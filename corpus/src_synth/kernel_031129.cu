// task: Apply Common Midpoint (CMP) stack, single precision, pre-sorted traces
// injection_type: divergent_thread

// args:   traces: input traces, [nTraces][nSamples], float
// bounds: nTraces > 0, nSamples > 0, traces is properly aligned for shared memory
// launch: gridDim.x * blockDim.x >= nTraces, blockDim.x = even

extern "C" __global__ void kernel_entry(float* traces, int nTraces, int nSamples) {
    extern __shared__ float sharedMem[];

    int traceIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (traceIdx >= nTraces) return;

    int sampleIdx = threadIdx.x / 2;
    int leftSample = 2 * sampleIdx;
    int rightSample = leftSample + 1;

    if (leftSample < nSamples && rightSample < nSamples) {
        sharedMem[leftSample] = traces[traceIdx * nSamples + leftSample];
        sharedMem[rightSample] = traces[traceIdx * nSamples + rightSample];
    } else {
        sharedMem[leftSample] = 0.0f;
        sharedMem[rightSample] = 0.0f;
    }

    if (threadIdx.x % 2 == 0) { // Introduce barrier divergence
        __syncthreads();
    }

    if (leftSample < nSamples && rightSample < nSamples) {
        float sum = sharedMem[leftSample] + sharedMem[rightSample];
        traces[traceIdx * nSamples + leftSample] = sum / 2.0f;
    }
}
