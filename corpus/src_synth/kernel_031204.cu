// task: Compute 3D histogram equalization for a seismic volume, atomic counting
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   data: input seismic data, float*; size: total number of elements in data, int; histSize: size of histogram, int; bins: bin boundaries for the histogram, float*
// bounds: size > 0, histSize > 1, bins is sorted
// launch: 1D grid, 1D block, linear mapping

__device__ __forceinline__
int findBin(float value, const float* bins, int histSize) {
    int bin = -1;
    for (int i = 0; i < histSize - 1; ++i) {
        if (value >= bins[i] && value < bins[i + 1]) {
            bin = i;
            break;
        }
    }
    return bin;
}

extern "C" __global__ void kernel_entry(float* data, int size, int histSize, const float* bins, int* histogram) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < size) {
        int bin = findBin(data[idx], bins, histSize);
        // Injected WAW race: plain non-atomic write instead of atomicAdd
        histogram[bin] = 1;
    }
}
