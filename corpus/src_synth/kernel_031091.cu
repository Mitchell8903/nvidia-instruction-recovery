// task: 3D gather from seismic volume (e.g., common shot gather CSG), single precision
// injection_type: war_data_race

// args:   out(float*): output array, data(float*): input seismic volume, idx(int*): index array, nSamples(int): number of samples per trace, nTraces(int): total number of traces, nDepth(int): depth dimension size
// bounds: 0 <= idx[i] < nSamples * nTraces for all i in [0, nDepth)
// launch: gridSize.x * gridSize.y * gridSize.z == nDepth, blockSize.x * blockSize.y * blockSize.z > 1

extern "C" __global__ void kernel_entry(float* out, const float* data, const int* idx, int nSamples, int nTraces, int nDepth) {
    long long globalIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (globalIdx < nDepth) {
        int sampleIndex = idx[globalIdx];
        int traceIndex = sampleIndex / nSamples;
        int sampleOffset = sampleIndex % nSamples;

        float value = data[sampleIndex * nTraces + traceIndex]; // Removed __syncthreads() here
        out[globalIdx] = value;
    }
}
